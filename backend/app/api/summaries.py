"""Grounded document summarization endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_summarization_service
from app.schemas.summary import SummaryRequest, SummaryResponse
from app.services.summarization_service import SummarizationService

router = APIRouter(tags=["summaries"])


@router.post(
    "/summaries",
    response_model=SummaryResponse,
    summary="Summarize one or more documents",
)
def create_summary(
    request: SummaryRequest,
    service: SummarizationService = Depends(get_summarization_service),
) -> SummaryResponse:
    """Summarize documents with page, section, document, or multi-document output."""
    return service.summarize(request)
