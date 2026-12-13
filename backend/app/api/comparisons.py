"""Multi-document comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_comparison_service
from app.schemas.comparison import ComparisonRequest, ComparisonResponse
from app.services.comparison_service import ComparisonService

router = APIRouter(tags=["comparisons"])


@router.post(
    "/comparisons",
    response_model=ComparisonResponse,
    summary="Compare multiple documents with citations",
)
def compare_documents(
    request: ComparisonRequest,
    service: ComparisonService = Depends(get_comparison_service),
) -> ComparisonResponse:
    """Retrieve evidence per aspect and return structured, cited findings."""
    return service.compare(request)
