"""FastAPI application factory and entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, comparisons, documents, evaluations, health, summaries
from app.config import Settings, get_settings
from app.core.container import ServiceContainer
from app.core.error_handlers import register_exception_handlers
from app.core.middleware import RateLimitMiddleware, RequestContextMiddleware
from app.llm.provider_factory import EmbeddingFactory, LLMFactory
from app.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    llm_factory: LLMFactory | None = None,
    embedding_factory: EmbeddingFactory | None = None,
    vector_store=None,
    database=None,
) -> FastAPI:
    """Build the FastAPI application.

    The factory accepts injectable providers so integration tests can run the
    complete API without external API calls.
    """
    app_settings = settings or get_settings()
    container = ServiceContainer(
        app_settings,
        llm_factory=llm_factory,
        embedding_factory=embedding_factory,
        vector_store=vector_store,
        database=database,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(app_settings.log_level, app_settings.log_json)
        container.initialize()
        logger.info(
            "Application starting",
            extra={
                "environment": app_settings.environment,
                "version": app_settings.app_version,
                "llm_provider": app_settings.llm_provider,
                "embedding_provider": app_settings.embedding_provider,
                "openai_configured": app_settings.has_openai_key,
                "gemini_configured": app_settings.has_gemini_key,
                "docs_enabled": app_settings.docs_enabled,
            },
        )
        try:
            yield
        finally:
            container.close()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Grounded document question answering over PDF and TXT files using "
            "semantic retrieval, ChromaDB, and configurable OpenAI or Gemini models."
        ),
        lifespan=lifespan,
        docs_url="/docs" if app_settings.docs_enabled else None,
        redoc_url="/redoc" if app_settings.docs_enabled else None,
        openapi_url="/openapi.json" if app_settings.docs_enabled else None,
        contact={"name": "Intelligent Document Q&A"},
    )
    app.state.container = container

    origins = app_settings.cors_origin_list
    # add_middleware inserts at the front of the stack, so the last added is
    # outermost: RequestContext -> CORS -> RateLimit -> routes.
    app.add_middleware(RateLimitMiddleware, settings=app_settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
    )
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(summaries.router)
    app.include_router(comparisons.router)
    app.include_router(evaluations.router)

    @app.get("/", tags=["system"], summary="Service information")
    def root() -> dict[str, str]:
        return {
            "name": app_settings.app_name,
            "version": app_settings.app_version,
            "status": "running",
            "docs": "/docs" if app_settings.docs_enabled else "disabled",
            "health": "/health",
        }

    return app


app = create_app()
