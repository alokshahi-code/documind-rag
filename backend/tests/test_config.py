"""Unit tests for configuration handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_blank_optional_values_are_none(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        similarity_threshold="",
        gemini_embedding_dimensions="",
        sqlite_path=tmp_path / "db.sqlite",
        upload_directory=tmp_path / "uploads",
        chroma_persist_directory=tmp_path / "chroma",
    )
    assert settings.similarity_threshold is None
    assert settings.gemini_embedding_dimensions is None


def test_relative_paths_are_resolved_against_project_root() -> None:
    settings = Settings(_env_file=None, sqlite_path="storage/test.db")
    assert settings.sqlite_path.is_absolute()
    assert settings.sqlite_path.name == "test.db"


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=300, chunk_overlap=300)


def test_similarity_threshold_range() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, similarity_threshold=1.4)


def test_secrets_are_not_in_public_summary(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="sk-super-secret",
        gemini_api_key="gemini-secret",
        sqlite_path=tmp_path / "db.sqlite",
        upload_directory=tmp_path / "uploads",
        chroma_persist_directory=tmp_path / "chroma",
    )
    summary = settings.public_summary()
    serialized = str(summary)
    assert "sk-super-secret" not in serialized
    assert "gemini-secret" not in serialized
    assert settings.has_openai_key is True
    assert settings.has_gemini_key is True


def test_embedding_signature_includes_dimensions(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="gemini",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimensions=768,
        sqlite_path=tmp_path / "db.sqlite",
        upload_directory=tmp_path / "uploads",
        chroma_persist_directory=tmp_path / "chroma",
    )
    assert settings.embedding_signature == "gemini:gemini-embedding-001:768"


def test_cors_origins_accept_comma_and_json_lists() -> None:
    comma = Settings(_env_file=None, cors_origins="http://a.test, http://b.test")
    assert comma.cors_origin_list == ["http://a.test", "http://b.test"]
    json_list = Settings(_env_file=None, cors_origins='["http://c.test"]')
    assert json_list.cors_origin_list == ["http://c.test"]


def test_max_file_size_bytes() -> None:
    settings = Settings(_env_file=None, max_file_size_mb=3)
    assert settings.max_file_size_bytes == 3 * 1024 * 1024
