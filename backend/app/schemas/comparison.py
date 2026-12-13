"""Pydantic schemas for multi-document comparison."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.config import ProviderName
from app.schemas.chat import SourceReference


class ComparisonRequest(BaseModel):
    """Validated request for comparing two or more documents."""

    document_ids: list[str] = Field(
        ..., min_length=2, max_length=5, description="Two to five documents to compare"
    )
    aspects: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Concepts to compare. A useful default set is used when omitted.",
    )
    top_k: int = Field(default=3, ge=1, le=10, description="Passages retrieved per document per aspect")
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
        if len(cleaned) < 2:
            raise ValueError("At least two distinct documents are required")
        return cleaned

    @field_validator("aspects")
    @classmethod
    def _clean_aspects(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            aspect = " ".join(item.split())[:200]
            if aspect and aspect not in cleaned:
                cleaned.append(aspect)
        return cleaned[:8]


class ComparisonDocument(BaseModel):
    """A document included in a comparison response."""

    document_id: str
    filename: str
    page_count: int


class ComparisonDifference(BaseModel):
    """One document-specific finding with its citation labels."""

    document_id: str
    filename: str
    statement: str
    citation_labels: list[str] = Field(default_factory=list)


class ComparisonAspect(BaseModel):
    """Structured findings for one comparison aspect."""

    aspect: str
    similarities: list[str] = Field(default_factory=list)
    differences: list[ComparisonDifference] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    raw_analysis: str | None = Field(
        default=None, description="Unparsed model output retained when structured JSON was invalid"
    )


class ComparisonResponse(BaseModel):
    """Structured, cited comparison of several documents."""

    documents: list[ComparisonDocument] = Field(default_factory=list)
    aspects: list[ComparisonAspect] = Field(default_factory=list)
    overall_summary: str
    provider: str
    model: str
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float
    generated_at: datetime
