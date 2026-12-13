"""Evaluation dataset, run, and history endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.deps import get_evaluation_service
from app.schemas.evaluation import (
    EvaluationCasesAdd,
    EvaluationDatasetCreate,
    EvaluationDatasetDetail,
    EvaluationDatasetResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
    EvaluationRunSummary,
)
from app.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


@router.post(
    "/datasets",
    response_model=EvaluationDatasetDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Create an evaluation dataset",
)
def create_dataset(
    payload: EvaluationDatasetCreate,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationDatasetDetail:
    return service.create_dataset(payload)


@router.get(
    "/datasets",
    response_model=list[EvaluationDatasetResponse],
    summary="List evaluation datasets",
)
def list_datasets(
    service: EvaluationService = Depends(get_evaluation_service),
) -> list[EvaluationDatasetResponse]:
    return service.list_datasets()


@router.get(
    "/datasets/{dataset_id}",
    response_model=EvaluationDatasetDetail,
    summary="Get an evaluation dataset with its cases",
)
def get_dataset(
    dataset_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationDatasetDetail:
    return service.get_dataset(dataset_id)


@router.post(
    "/datasets/{dataset_id}/cases",
    response_model=EvaluationDatasetDetail,
    summary="Add cases to an evaluation dataset",
)
def add_cases(
    dataset_id: str,
    payload: EvaluationCasesAdd,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationDatasetDetail:
    return service.add_cases(dataset_id, payload.cases)


@router.delete(
    "/datasets/{dataset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an evaluation dataset and its runs",
)
def delete_dataset(
    dataset_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> Response:
    service.delete_dataset(dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/datasets/{dataset_id}/runs",
    response_model=EvaluationRunResponse,
    summary="Run a dataset against the live RAG pipeline",
)
def run_evaluation(
    dataset_id: str,
    payload: EvaluationRunRequest | None = None,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunResponse:
    return service.run(dataset_id, payload or EvaluationRunRequest())


@router.get(
    "/runs",
    response_model=list[EvaluationRunSummary],
    summary="List historical evaluation runs",
)
def list_runs(
    dataset_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    service: EvaluationService = Depends(get_evaluation_service),
) -> list[EvaluationRunSummary]:
    return service.list_runs(dataset_id=dataset_id, limit=limit)


@router.get(
    "/runs/{run_id}",
    response_model=EvaluationRunResponse,
    summary="Get a full evaluation run",
)
def get_run(
    run_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunResponse:
    return service.get_run(run_id)
