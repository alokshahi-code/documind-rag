"""Pydantic schemas for document endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    """Public metadata for an ingested document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    file_type: str
    mime_type: str
    size_bytes: int
    sha256: str
    status: Literal["processing", "ready", "failed"]
    page_count: int
    chunk_count: int
    embedding_provider: str
    embedding_model: str
    embedding_signature: str
    title: str | None = None
    author: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None
    compatible_with_current_embedding: bool = True


class UploadItemResult(BaseModel):
    """Outcome for one file in a (possibly multi-file) upload."""

    filename: str
    status: Literal["created", "duplicate", "failed"]
    message: str
    document: DocumentResponse | None = None
    existing_document_id: str | None = None


class UploadResponse(BaseModel):
    """Aggregate upload result."""

    results: list[UploadItemResult] = Field(default_factory=list)
    total: int
    succeeded: int
    duplicates: int
    failed: int


class DocumentPageResponse(BaseModel):
    """One page of extracted text returned by the preview endpoint."""

    page_number: int
    text: str


class DocumentHighlight(BaseModel):
    """Character range to highlight inside a preview page."""

    page_number: int
    start: int
    end: int


class DocumentPreviewResponse(BaseModel):
    """Bounded, read-only preview of a document's stored page text."""

    document_id: str
    filename: str
    file_type: str
    page_count: int
    pages: list[DocumentPageResponse] = Field(default_factory=list)
    highlights: list[DocumentHighlight] = Field(default_factory=list)
    highlight: str | None = None
    truncated: bool = False
