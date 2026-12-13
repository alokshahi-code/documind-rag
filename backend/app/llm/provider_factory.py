"""Factory for AI providers.

Providers are constructed lazily so the API can start, serve health checks, and
show configuration guidance even when an API key is missing.
"""

from __future__ import annotations

from collections.abc import Callable

from app.config import ProviderName, Settings
from app.core.exceptions import ProviderConfigurationError
from app.llm.base import EmbeddingProvider, LLMProvider
from app.llm.gemini_provider import GeminiEmbeddingProvider, GeminiLLMProvider
from app.llm.openai_provider import OpenAIEmbeddingProvider, OpenAILLMProvider
from app.utils.logger import get_logger

logger = get_logger(__name__)

LLMFactory = Callable[[Settings, ProviderName], LLMProvider]
EmbeddingFactory = Callable[[Settings, ProviderName], EmbeddingProvider]

PROVIDER_LABELS = {"openai": "OpenAI", "gemini": "Google Gemini"}


def _provider_name(value: str) -> ProviderName:
    normalized = value.strip().lower()
    if normalized not in {"openai", "gemini"}:
        raise ProviderConfigurationError(
            f"Unknown provider '{value}'. Supported providers are: openai, gemini."
        )
    return normalized  # type: ignore[return-value]


def create_llm_provider(settings: Settings, provider: str | None = None) -> LLMProvider:
    """Build an LLM provider or raise a safe configuration error."""
    name = _provider_name(provider or settings.llm_provider)
    if not settings.api_key_for(name):
        env_name = "OPENAI_API_KEY" if name == "openai" else "GEMINI_API_KEY"
        raise ProviderConfigurationError(
            f"{PROVIDER_LABELS[name]} is selected but {env_name} is not configured. "
            "Add the key to your .env file and restart the backend."
        )
    try:
        if name == "openai":
            return OpenAILLMProvider(settings)
        return GeminiLLMProvider(settings)
    except Exception as exc:  # noqa: BLE001 - convert to a client-safe error
        logger.exception("Failed to initialise LLM provider", extra={"provider": name})
        raise ProviderConfigurationError(
            f"The {PROVIDER_LABELS[name]} language model provider could not be initialised."
        ) from exc


def create_embedding_provider(settings: Settings, provider: str | None = None) -> EmbeddingProvider:
    """Build an embedding provider or raise a safe configuration error."""
    name = _provider_name(provider or settings.embedding_provider)
    if not settings.api_key_for(name):
        env_name = "OPENAI_API_KEY" if name == "openai" else "GEMINI_API_KEY"
        raise ProviderConfigurationError(
            f"{PROVIDER_LABELS[name]} embeddings are selected but {env_name} is not configured. "
            "Add the key to your .env file and restart the backend."
        )
    try:
        if name == "openai":
            return OpenAIEmbeddingProvider(settings)
        return GeminiEmbeddingProvider(settings)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to initialise embedding provider", extra={"provider": name})
        raise ProviderConfigurationError(
            f"The {PROVIDER_LABELS[name]} embedding provider could not be initialised."
        ) from exc


def provider_catalog(settings: Settings) -> list[dict[str, object]]:
    """Describe all supported providers without revealing secrets."""
    catalog: list[dict[str, object]] = []
    for name in ("openai", "gemini"):
        catalog.append(
            {
                "name": name,
                "label": PROVIDER_LABELS[name],
                "configured": bool(settings.api_key_for(name)),
                "selected": name == settings.llm_provider,
                "llm_model": settings.llm_model_for(name),
                "embedding_model": settings.embedding_model_for(name),
            }
        )
    return catalog
