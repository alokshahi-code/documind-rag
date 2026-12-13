"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from app.core.container import ServiceContainer
from app.services.chat_history_service import ChatHistoryService
from app.services.comparison_service import ComparisonService
from app.services.document_service import DocumentService
from app.services.evaluation_service import EvaluationService
from app.services.rag_service import RAGService
from app.services.summarization_service import SummarizationService


def get_container(request: Request) -> ServiceContainer:
    """Return the application-wide service container."""
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - indicates a wiring bug
        raise RuntimeError("Service container is not initialised")
    return container


def get_document_service(request: Request) -> DocumentService:
    return get_container(request).document_service


def get_rag_service(request: Request) -> RAGService:
    return get_container(request).rag_service


def get_chat_history(request: Request) -> ChatHistoryService:
    return get_container(request).chat_history


def get_summarization_service(request: Request) -> SummarizationService:
    return get_container(request).summarization_service


def get_comparison_service(request: Request) -> ComparisonService:
    return get_container(request).comparison_service


def get_evaluation_service(request: Request) -> EvaluationService:
    return get_container(request).evaluation_service
