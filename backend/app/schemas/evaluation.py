"""Pydantic schemas for the RAG evaluation dashboard."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.config import ProviderName
from app.schemas.chat import SourceReference


class EvaluationCaseInput(BaseModel):
    """One evaluation question with optional expectations."""

    question: str = Field(..., min_length=2, max_length=4000)
    expected_answer: str | None = Field(default=None, max_length=8000)
    expected_keywords: list[str] = Field(default_factory=list, max_length=30)
    expected_document_ids: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        question = " ".join(value.split())
        if not question:
            raise ValueError("Question must not be empty")
        return question

    @field_validator("expected_keywords")
    @classmethod
    def _clean_keywords(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            keyword = " ".join(str(item).split())[:120]
            if keyword and keyword not in cleaned:
                cleaned.append(keyword)
        return cleaned

    @field_validator("expected_document_ids")
    @classmethod
    def _clean_document_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            candidate = str(item).strip()
            if candidate and candidate not in cleaned:
                cleaned.append(candidate)
        return cleaned


class EvaluationDatasetCreate(BaseModel):
    """Create a named dataset with one or more questions."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    cases: list[EvaluationCaseInput] = Field(..., min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        name = " ".join(value.split())
        if not name:
            raise ValueError("Dataset name must not be empty")
        return name[:120]


class EvaluationCasesAdd(BaseModel):
    """Append questions to an existing dataset."""

    cases: list[EvaluationCaseInput] = Field(..., min_length=1, max_length=100)


class EvaluationCaseResponse(BaseModel):
    """Stored evaluation question."""

    id: str
    question: str
    expected_answer: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    expected_document_ids: list[str] = Field(default_factory=list)
    created_at: datetime


class EvaluationDatasetResponse(BaseModel):
    """Dataset summary."""

    id: str
    name: str
    description: str | None = None
    case_count: int = 0
    created_at: datetime
    updated_at: datetime


class EvaluationDatasetDetail(EvaluationDatasetResponse):
    """Dataset with its questions."""

    cases: list[EvaluationCaseResponse] = Field(default_factory=list)


class EvaluationRunRequest(BaseModel):
    """Configure one evaluation run against the live RAG pipeline."""

    document_ids: list[str] | None = Field(
        default=None,
        max_length=50,
        description="Optional corpus scope. Each case's expected_document_ids are used when omitted.",
    )
    top_k: int | None = Field(default=None, ge=1, le=20)
    llm_provider: ProviderName | None = None

    @field_validator("document_ids")
    @classmethod
    def _dedupe_documents(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            candidate = str(item).strip()
            if candidate and candidate not in cleaned:
                cleaned.append(candidate)
        return cleaned or None


class EvaluationCaseResult(BaseModel):
    """Answer and real metrics for one evaluation question."""

    case_id: str | None = None
    question: str
    answer: str
    expected_answer: str | None = None
    sources: list[SourceReference] = Field(default_factory=list)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    insufficient_context: bool = False
    latency_ms: float | None = None


class EvaluationMetrics(BaseModel):
    """Aggregate metrics for a run."""

    case_count: int = 0
    retrieval_hit_rate: float | None = None
    citation_rate: float | None = None
    keyword_recall: float | None = None
    answer_f1: float | None = None
    grounding_score: float | None = None
    insufficient_context_rate: float | None = None
    avg_latency_ms: float | None = None


class EvaluationRunSummary(BaseModel):
    """Historical run summary without per-case detail."""

    id: str
    dataset_id: str
    dataset_name: str
    provider: str
    model: str
    status: str
    top_k: int
    metrics: EvaluationMetrics
    error_message: str | None = None
    started_at: datetime
    completed_at: datetime | None = None


class EvaluationRunResponse(EvaluationRunSummary):
    """Full run with per-question results and citations."""

    results: list[EvaluationCaseResult] = Field(default_factory=list)
