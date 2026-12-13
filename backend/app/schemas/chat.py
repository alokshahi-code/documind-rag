"""Pydantic schemas for RAG queries and conversation history."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import ProviderName


class QueryRequest(BaseModel):
    """Validated chat query payload."""

    question: str = Field(..., min_length=2, max_length=4000, description="Natural-language question")
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional allow-list of document IDs to search. Searches all documents when omitted.",
        max_length=50,
    )
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve")
    similarity_threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Minimum cosine similarity (0-1)"
    )
    llm_provider: ProviderName | None = Field(
        default=None, description="Override the configured LLM provider for this request"
    )
    session_id: str | None = Field(
        default=None, description="Existing chat session ID; a new session is created when omitted"
    )
    debug: bool = Field(default=False, description="Include retrieved chunks and scores in the response")

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        question = " ".join(value.split())
        if not question:
            raise ValueError("Question must not be empty")
        if len(question) > 4000:
            raise ValueError("Question must be at most 4000 characters")
        return question

    @field_validator("document_ids")
    @classmethod
    def _dedupe_document_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            candidate = item.strip()
            if candidate and candidate not in cleaned:
                cleaned.append(candidate)
        return cleaned or None


class SourceReference(BaseModel):
    """A cited document chunk returned with an answer."""

    label: str = Field(description="Citation label such as S1")
    document_id: str
    filename: str
    page_number: int | None = None
    page_end: int | None = None
    chunk_id: str
    similarity: float = Field(ge=0.0, le=1.0)
    snippet: str


class RetrievedChunk(BaseModel):
    """Full retrieval diagnostics for debug mode."""

    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    page_end: int | None = None
    similarity: float
    text: str


class ChatResponse(BaseModel):
    """Answer, citations, and retrieval metadata."""

    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    session_id: str
    message_id: str
    provider: str
    model: str
    insufficient_context: bool = False
    warnings: list[str] = Field(default_factory=list)
    retrieval: list[RetrievedChunk] | None = None
    latency_ms: float
    created_at: datetime


class ChatSessionCreate(BaseModel):
    """Payload for creating a conversation."""

    title: str = Field(default="New conversation", max_length=200)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        return " ".join(value.split()) or "New conversation"


class ChatSessionResponse(BaseModel):
    """Conversation summary."""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ChatSessionUpdate(BaseModel):
    """Payload for renaming a conversation."""

    title: str = Field(..., min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        title = " ".join(value.split())
        if not title:
            raise ValueError("Title must not be empty")
        return title[:200]


class ChatMessageResponse(BaseModel):
    """Persisted message representation."""

    id: str
    role: Literal["user", "assistant"]
    content: str
    sources: list[SourceReference] = Field(default_factory=list)
    retrieval: list[RetrievedChunk] | None = None
    provider: str | None = None
    model: str | None = None
    latency_ms: float | None = None
    insufficient_context: bool = False
    created_at: datetime


class ChatSessionDetail(ChatSessionResponse):
    """Session with messages."""

    messages: list[ChatMessageResponse] = Field(default_factory=list)


class ClearConversationResponse(BaseModel):
    """Result of clearing a conversation."""

    session_id: str
    deleted_messages: int
