"""Application configuration.

All runtime configuration is loaded from environment variables (and an
optional ``.env`` file).  Credentials are held as :class:`~pydantic.SecretStr`
so they are never accidentally written to logs or API responses.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

ProviderName = Literal["openai", "gemini"]


class Settings(BaseSettings):
    """Typed application settings.

    Relative paths are resolved against the repository root, which keeps the
    application independent of the shell's current working directory.
    """

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ app
    app_name: str = "Intelligent Document Q&A"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    log_json: bool = False

    # --------------------------------------------------------------- providers
    llm_provider: ProviderName = "gemini"
    embedding_provider: ProviderName = "gemini"

    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    openai_llm_model: str = "gpt-4o-mini"
    gemini_llm_model: str = "gemini-3.5-flash"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int | None = None

    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 1200
    llm_json_max_output_tokens: int = 4096
    api_timeout_seconds: float = 60.0

    # ---------------------------------------------------------------- retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    similarity_threshold: float | None = None
    max_context_chars: int = 16000
    include_chat_history: bool = True
    chat_history_max_turns: int = 4

    # --------------------------------------------------- summaries / comparison
    summary_chunk_chars: int = 6000
    summary_max_input_chars: int = 12000
    summary_pages_per_group: int = 2
    comparison_top_k: int = 3
    comparison_max_aspects: int = 8

    # -------------------------------------------------------------- evaluation
    evaluation_max_cases: int = 100
    evaluation_default_top_k: int = 5

    # -------------------------------------------------------------- vector store
    vector_db: Literal["chroma"] = "chroma"
    chroma_persist_directory: Path = PROJECT_ROOT / "storage" / "chroma_db"
    chroma_collection_prefix: str = "document_chunks"

    # ---------------------------------------------------------------- ingestion
    upload_directory: Path = PROJECT_ROOT / "storage" / "uploads"
    max_file_size_mb: int = 20
    max_files_per_request: int = 10
    embedding_batch_size: int = 32
    embedding_max_retries: int = 3
    embedding_retry_base_delay_seconds: float = 0.75

    # ---------------------------------------------------------------- persistence
    sqlite_path: Path = PROJECT_ROOT / "storage" / "app.db"
    database_echo: bool = False

    # ---------------------------------------------------------------- security
    cors_origins: str = "*"
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 120
    rate_limit_window_seconds: int = 60
    trust_proxy_headers: bool = False
    docs_enabled: bool = True

    # ------------------------------------------------------------------ helpers
    @field_validator(
        "chroma_persist_directory",
        "upload_directory",
        "sqlite_path",
        mode="before",
    )
    @classmethod
    def _resolve_storage_path(cls, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @field_validator("chunk_size")
    @classmethod
    def _validate_chunk_size(cls, value: int) -> int:
        if value < 100:
            raise ValueError("CHUNK_SIZE must be at least 100 characters")
        if value > 8000:
            raise ValueError("CHUNK_SIZE must not exceed 8000 characters")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CHUNK_OVERLAP must be zero or greater")
        return value

    @field_validator("top_k")
    @classmethod
    def _validate_top_k(cls, value: int) -> int:
        if not 1 <= value <= 50:
            raise ValueError("TOP_K must be between 1 and 50")
        return value

    @field_validator("similarity_threshold", "gemini_embedding_dimensions", mode="before")
    @classmethod
    def _blank_optional_number(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("similarity_threshold")
    @classmethod
    def _validate_threshold(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("SIMILARITY_THRESHOLD must be between 0.0 and 1.0")
        return value

    @field_validator(
        "summary_chunk_chars",
        "summary_max_input_chars",
        "summary_pages_per_group",
        "comparison_top_k",
        "comparison_max_aspects",
        "evaluation_max_cases",
        "evaluation_default_top_k",
        "llm_json_max_output_tokens",
    )
    @classmethod
    def _validate_positive_limits(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Feature limits must be at least 1")
        return value

    @field_validator("max_file_size_mb")
    @classmethod
    def _validate_file_size(cls, value: int) -> int:
        if not 1 <= value <= 200:
            raise ValueError("MAX_FILE_SIZE_MB must be between 1 and 200")
        return value

    @field_validator("openai_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _blank_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.gemini_embedding_dimensions is not None and not (
            128 <= self.gemini_embedding_dimensions <= 3072
        ):
            raise ValueError("GEMINI_EMBEDDING_DIMENSIONS must be between 128 and 3072")
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if not raw:
            return ["*"]
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError("CORS_ORIGINS must be a JSON array or comma list") from exc
            if not isinstance(parsed, list):
                raise ValueError("CORS_ORIGINS JSON value must be an array")
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def has_openai_key(self) -> bool:
        return self.openai_api_key is not None

    @property
    def has_gemini_key(self) -> bool:
        return self.gemini_api_key is not None

    def api_key_for(self, provider: str) -> str | None:
        """Return the raw key for *provider* without ever logging it."""
        secret = self.openai_api_key if provider == "openai" else self.gemini_api_key
        return secret.get_secret_value() if secret is not None else None

    def embedding_model_for(self, provider: str) -> str:
        return (
            self.openai_embedding_model
            if provider == "openai"
            else self.gemini_embedding_model
        )

    def llm_model_for(self, provider: str) -> str:
        return self.openai_llm_model if provider == "openai" else self.gemini_llm_model

    @property
    def embedding_signature(self) -> str:
        """Stable identifier for the active embedding vector space.

        Vectors from different models/providers are not comparable, so each
        signature receives its own Chroma collection.
        """
        model = self.embedding_model_for(self.embedding_provider)
        suffix = ""
        if self.embedding_provider == "gemini" and self.gemini_embedding_dimensions:
            suffix = f":{self.gemini_embedding_dimensions}"
        return f"{self.embedding_provider}:{model}{suffix}"

    def ensure_directories(self) -> None:
        for directory in (
            self.upload_directory,
            self.chroma_persist_directory,
            self.sqlite_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def public_summary(self) -> dict[str, object]:
        """Configuration safe to expose through the API (no secrets)."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "environment": self.environment,
            "llm_provider": self.llm_provider,
            "embedding_provider": self.embedding_provider,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "max_file_size_mb": self.max_file_size_mb,
            "max_files_per_request": self.max_files_per_request,
            "summary_chunk_chars": self.summary_chunk_chars,
            "comparison_top_k": self.comparison_top_k,
            "evaluation_max_cases": self.evaluation_max_cases,
            "vector_db": self.vector_db,
            "embedding_signature": self.embedding_signature,
            "rate_limit_enabled": self.rate_limit_enabled,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the settings cache (used by tests)."""
    get_settings.cache_clear()
