"""Dependency container and application wiring."""

from __future__ import annotations

import threading
from collections.abc import Callable

from app.config import ProviderName, Settings
from app.database.database import Database
from app.llm.base import EmbeddingProvider, LLMProvider
from app.llm.provider_factory import (
    EmbeddingFactory,
    LLMFactory,
    create_embedding_provider,
    create_llm_provider,
    provider_catalog,
)
from app.services.chat_history_service import ChatHistoryService
from app.services.chunking_service import ChunkingService
from app.services.comparison_service import ComparisonService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.evaluation_service import EvaluationService
from app.services.page_text_service import PageTextService
from app.services.rag_service import RAGService
from app.services.summarization_service import SummarizationService
from app.services.vector_store import ChromaVectorStore
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ServiceContainer:
    """Constructs and owns application services and provider instances.

    Providers are created lazily and cached. This keeps startup resilient when
    API keys are missing while still returning actionable configuration errors on
    the first operation that requires a provider.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        llm_factory: LLMFactory | None = None,
        embedding_factory: EmbeddingFactory | None = None,
        vector_store: ChromaVectorStore | None = None,
        database: Database | None = None,
    ) -> None:
        self.settings = settings
        self.database = database or Database(settings.sqlite_path, echo=settings.database_echo)
        self.vector_store = vector_store or ChromaVectorStore(
            settings.chroma_persist_directory,
            collection_prefix=settings.chroma_collection_prefix,
        )
        self.chunker = ChunkingService(settings.chunk_size, settings.chunk_overlap)
        self.chat_history = ChatHistoryService(self.database)
        self.page_text = PageTextService(self.database, settings)

        self._llm_factory: LLMFactory = llm_factory or create_llm_provider
        self._embedding_factory: EmbeddingFactory = embedding_factory or create_embedding_provider

        self._llm_cache: dict[str, LLMProvider] = {}
        self._embedding_cache: dict[str, EmbeddingProvider] = {}
        self._embedding_service: EmbeddingService | None = None
        self._lock = threading.Lock()

        self.document_service = DocumentService(
            settings,
            self.database,
            self.vector_store,
            self.chunker,
            self.get_embedding_service,
            self.page_text,
        )
        self.rag_service = RAGService(
            settings,
            self.database,
            self.vector_store,
            self.get_embedding_service,
            self.get_llm_provider,
            self.chat_history,
        )
        self.summarization_service = SummarizationService(
            settings,
            self.database,
            self.document_service,
            self.get_llm_provider,
        )
        self.comparison_service = ComparisonService(
            settings,
            self.database,
            self.vector_store,
            self.get_embedding_service,
            self.get_llm_provider,
        )
        self.evaluation_service = EvaluationService(
            settings,
            self.database,
            self.rag_service,
        )
        self._initialized = False

    # ------------------------------------------------------------------ lifecycle
    def initialize(self) -> None:
        if self._initialized:
            return
        self.settings.ensure_directories()
        self.database.initialize()
        self._initialized = True
        logger.info(
            "Service container initialised",
            extra={
                "environment": self.settings.environment,
                "llm_provider": self.settings.llm_provider,
                "embedding_provider": self.settings.embedding_provider,
                "embedding_signature": self.settings.embedding_signature,
                "vector_db": self.settings.vector_db,
            },
        )

    def close(self) -> None:
        self.database.dispose()
        logger.info("Service container shut down")

    # ------------------------------------------------------------------ providers
    def get_llm_provider(self, name: str | None = None) -> LLMProvider:
        """Return a cached provider, creating it on first use."""
        provider_name: ProviderName = (name or self.settings.llm_provider).lower()  # type: ignore[assignment]
        with self._lock:
            cached = self._llm_cache.get(provider_name)
            if cached is not None:
                return cached
            provider = self._llm_factory(self.settings, provider_name)
            self._llm_cache[provider_name] = provider
            return provider

    def get_embedding_service(self) -> EmbeddingService:
        """Return the batching service for the configured embedding provider."""
        with self._lock:
            if self._embedding_service is None:
                provider = self._embedding_cache.get(self.settings.embedding_provider)
                if provider is None:
                    provider = self._embedding_factory(
                        self.settings, self.settings.embedding_provider
                    )
                    self._embedding_cache[self.settings.embedding_provider] = provider
                self._embedding_service = EmbeddingService(
                    provider, batch_size=self.settings.embedding_batch_size
                )
            return self._embedding_service

    def get_embedding_provider(self) -> EmbeddingProvider:
        self.get_embedding_service()
        assert self._embedding_service is not None
        return self._embedding_service.provider

    def providers_catalog(self) -> list[dict[str, object]]:
        return provider_catalog(self.settings)

    # ------------------------------------------------------------------ health
    def health_components(self) -> list[dict[str, str]]:
        components: list[dict[str, str]] = []
        components.append(
            {
                "name": "database",
                "status": "ok" if self.database.ping() else "error",
                "detail": "SQLite metadata store",
            }
        )
        vector_ok = self.vector_store.ping()
        components.append(
            {
                "name": "vector_store",
                "status": "ok" if vector_ok else "error",
                "detail": "ChromaDB persistent collection",
            }
        )
        llm_configured = bool(self.settings.api_key_for(self.settings.llm_provider))
        embedding_configured = bool(
            self.settings.api_key_for(self.settings.embedding_provider)
        )
        components.append(
            {
                "name": "llm_provider",
                "status": "ok" if llm_configured else "degraded",
                "detail": (
                    f"{self.settings.llm_provider} configured"
                    if llm_configured
                    else f"{self.settings.llm_provider} API key is missing"
                ),
            }
        )
        components.append(
            {
                "name": "embedding_provider",
                "status": "ok" if embedding_configured else "degraded",
                "detail": (
                    f"{self.settings.embedding_provider} configured"
                    if embedding_configured
                    else f"{self.settings.embedding_provider} API key is missing"
                ),
            }
        )
        return components
