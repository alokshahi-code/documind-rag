"""Provider catalog and health schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProviderInfo(BaseModel):
    """Safe provider description without credentials."""

    name: Literal["openai", "gemini"]
    label: str
    configured: bool
    selected: bool
    llm_model: str
    embedding_model: str


class ProvidersResponse(BaseModel):
    """Configured and available AI providers."""

    llm_provider: str
    embedding_provider: str
    embedding_signature: str
    providers: list[ProviderInfo]
    available_llm_providers: list[str]
    available_embedding_providers: list[str]


class ComponentHealth(BaseModel):
    """Status of one application dependency."""

    name: str
    status: Literal["ok", "degraded", "error"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Liveness/readiness report."""

    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    environment: str
    timestamp: str
    components: list[ComponentHealth] = Field(default_factory=list)


class PublicConfigResponse(BaseModel):
    """Frontend-safe runtime configuration."""

    app_name: str
    app_version: str
    environment: str
    llm_provider: str
    embedding_provider: str
    embedding_signature: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float | None
    max_file_size_mb: int
    max_files_per_request: int
    supported_extensions: list[str]
    rate_limit_enabled: bool
