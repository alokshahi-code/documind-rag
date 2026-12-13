"""Pydantic schemas for document summarization."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import ProviderName

SummaryStyle = Literal["short", "medium", "detailed"]
SummaryGranularity = Literal["document", "page", "section", "multi"]


class SummaryRequest(BaseModel):
    """Validated request for a grounded document summary."""

    document_ids: list[str] = Field(
        ..., min_length=1, max_length=10, description="Documents to summarize"
    )
    style: SummaryStyle = Field(default="medium", description="Summary length and depth")
    granularity: SummaryGranularity = Field(
        default="document",
        description="document: one summary; page: page groups; section: detected headings; multi: per-document plus combined",
    )
    page_start: int | None = Field(default=None, ge=1, description="First page (single document only)")
    page_end: int | None = Field(default=None, ge=1, description="Last page (single document only)")
    llm_provider: ProviderName | None = Field(
        default=None, description="Override the configured LLM provider"
    )

    @field_validator("document_ids")
    @classmethod
    def _dedupe_documents(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            candidate = item.strip()
            if candidate and candidate not in cleaned:
                cleaned.append(candidate)
        if not cleaned:
            raise ValueError("At least one document is required")
        return cleaned

    @model_validator(mode="after")
    def _validate_range(self) -> SummaryRequest:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must be provided together")
        if self.page_start is not None and self.page_end is not None:
            if self.page_start > self.page_end:
                raise ValueError("page_start must not be greater than page_end")
            if len(self.document_ids) != 1:
                raise ValueError("A page range can only be used with one document")
        return self


class SummaryDocumentInfo(BaseModel):
    """A document included in a summary response."""

    document_id: str
    filename: str
    page_count: int
    pages_summarized: int


class SummarySection(BaseModel):
    """A page-group, section, or per-document summary block."""

    label: str
    document_id: str
    filename: str
    page_start: int | None = None
    page_end: int | None = None
    summary: str


class SummaryResponse(BaseModel):
    """Grounded summary with the real page provenance used to produce it."""

    summary: str
    style: SummaryStyle
    granularity: SummaryGranularity
    documents: list[SummaryDocumentInfo] = Field(default_factory=list)
    sections: list[SummarySection] = Field(default_factory=list)
    provider: str
    model: str
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float
    generated_at: datetime
