"""Health, provider catalog, and public configuration endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import get_container
from app.config import Settings
from app.core.container import ServiceContainer
from app.schemas.providers import (
    ComponentHealth,
    HealthResponse,
    ProviderInfo,
    ProvidersResponse,
    PublicConfigResponse,
)
from app.utils.file_validation import SUPPORTED_EXTENSIONS

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Application health")
def health(
    response: Response, container: ServiceContainer = Depends(get_container)
) -> HealthResponse:
    """Report database, vector store, and provider configuration status."""
    settings = container.settings
    raw_components = container.health_components()
    components = [ComponentHealth.model_validate(item) for item in raw_components]

    statuses = {component.status for component in components}
    if any(component.name == "database" and component.status == "error" for component in components):
        overall = "unhealthy"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif statuses & {"degraded", "error"}:
        overall = "degraded"
    else:
        overall = "healthy"

    return HealthResponse(
        status=overall,  # type: ignore[arg-type]
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc).isoformat(),
        components=components,
    )


@router.get(
    "/providers",
    response_model=ProvidersResponse,
    summary="Available AI providers (no secrets)",
)
def providers(container: ServiceContainer = Depends(get_container)) -> ProvidersResponse:
    """Return configured providers, selected models, and availability."""
    settings = container.settings
    catalog = [ProviderInfo.model_validate(item) for item in container.providers_catalog()]
    configured = [item.name for item in catalog if item.configured]
    return ProvidersResponse(
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        embedding_signature=settings.embedding_signature,
        providers=catalog,
        available_llm_providers=configured,
        available_embedding_providers=configured,
    )


@router.get(
    "/config",
    response_model=PublicConfigResponse,
    summary="Frontend-safe runtime configuration",
)
def public_config(container: ServiceContainer = Depends(get_container)) -> PublicConfigResponse:
    """Expose non-sensitive defaults used by the Streamlit client."""
    settings: Settings = container.settings
    return PublicConfigResponse(
        **settings.public_summary(),
        supported_extensions=sorted(SUPPORTED_EXTENSIONS),
    )
