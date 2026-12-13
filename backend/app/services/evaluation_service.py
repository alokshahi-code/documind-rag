"""Persistent evaluation datasets, runs, and real RAG metrics."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.config import Settings
from app.core.exceptions import (
    DatasetNotFoundError,
    EvaluationRunNotFoundError,
    ValidationError,
)
from app.database.database import Database
from app.database.models import (
    EvaluationCase,
    EvaluationDataset,
    EvaluationResult,
    EvaluationRun,
)
from app.schemas.chat import SourceReference
from app.schemas.evaluation import (
    EvaluationCaseInput,
    EvaluationCaseResponse,
    EvaluationCaseResult,
    EvaluationDatasetCreate,
    EvaluationDatasetDetail,
    EvaluationDatasetResponse,
    EvaluationMetrics,
    EvaluationRunRequest,
    EvaluationRunResponse,
    EvaluationRunSummary,
)
from app.services.rag_service import RAGService
from app.utils import metrics as metric_utils
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _dump_list(values: list[str] | None) -> str | None:
    return json.dumps(values or [], ensure_ascii=False)


def _load_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def _dump_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _load_json(raw: str | None) -> dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _load_sources(raw: str | None) -> list[SourceReference]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    sources: list[SourceReference] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            sources.append(SourceReference.model_validate(item))
        except (ValueError, TypeError):
            continue
    return sources


class EvaluationService:
    """Create datasets, execute runs, and retain historical metrics."""

    def __init__(self, settings: Settings, database: Database, rag_service: RAGService) -> None:
        self.settings = settings
        self.database = database
        self.rag_service = rag_service

    # --------------------------------------------------------------- datasets
    def create_dataset(self, payload: EvaluationDatasetCreate) -> EvaluationDatasetDetail:
        if len(payload.cases) > self.settings.evaluation_max_cases:
            raise ValidationError(
                f"At most {self.settings.evaluation_max_cases} cases can be added at once."
            )
        try:
            with self.database.session() as session:
                dataset = EvaluationDataset(
                    name=payload.name,
                    description=(payload.description or "").strip() or None,
                )
                session.add(dataset)
                session.flush()
                for case in payload.cases:
                    session.add(self._case_entity(dataset.id, case))
                session.flush()
                session.refresh(dataset)
                return self._dataset_detail(dataset)
        except IntegrityError as exc:
            raise ValidationError(
                f"A dataset named '{payload.name}' already exists."
            ) from exc

    def list_datasets(self) -> list[EvaluationDatasetResponse]:
        with self.database.session() as session:
            counts = dict(
                session.execute(
                    select(EvaluationCase.dataset_id, func.count(EvaluationCase.id)).group_by(
                        EvaluationCase.dataset_id
                    )
                ).all()
            )
            datasets = session.scalars(
                select(EvaluationDataset).order_by(EvaluationDataset.updated_at.desc())
            ).all()
            return [
                EvaluationDatasetResponse(
                    id=dataset.id,
                    name=dataset.name,
                    description=dataset.description,
                    case_count=int(counts.get(dataset.id, 0)),
                    created_at=dataset.created_at,
                    updated_at=dataset.updated_at,
                )
                for dataset in datasets
            ]

    def get_dataset(self, dataset_id: str) -> EvaluationDatasetDetail:
        with self.database.session() as session:
            dataset = session.get(EvaluationDataset, dataset_id)
            if dataset is None:
                raise DatasetNotFoundError(
                    f"Evaluation dataset '{dataset_id}' was not found."
                )
            return self._dataset_detail(dataset)

    def add_cases(
        self, dataset_id: str, cases: list[EvaluationCaseInput]
    ) -> EvaluationDatasetDetail:
        with self.database.session() as session:
            dataset = session.get(EvaluationDataset, dataset_id)
            if dataset is None:
                raise DatasetNotFoundError(
                    f"Evaluation dataset '{dataset_id}' was not found."
                )
            existing = int(
                session.scalar(
                    select(func.count(EvaluationCase.id)).where(
                        EvaluationCase.dataset_id == dataset_id
                    )
                )
                or 0
            )
            if existing + len(cases) > self.settings.evaluation_max_cases:
                raise ValidationError(
                    f"Datasets are limited to {self.settings.evaluation_max_cases} cases."
                )
            for case in cases:
                session.add(self._case_entity(dataset_id, case))
            dataset.updated_at = datetime.now(timezone.utc)
            session.flush()
            session.refresh(dataset)
            return self._dataset_detail(dataset)

    def delete_dataset(self, dataset_id: str) -> None:
        with self.database.session() as session:
            dataset = session.get(EvaluationDataset, dataset_id)
            if dataset is None:
                raise DatasetNotFoundError(
                    f"Evaluation dataset '{dataset_id}' was not found."
                )
            session.delete(dataset)

    # ------------------------------------------------------------------- runs
    def run(self, dataset_id: str, payload: EvaluationRunRequest) -> EvaluationRunResponse:
        dataset = self.get_dataset(dataset_id)
        if not dataset.cases:
            raise ValidationError("The dataset has no cases to evaluate.")
        provider = self.rag_service.provider_for(payload.llm_provider)
        top_k = payload.top_k or self.settings.evaluation_default_top_k

        with self.database.session() as session:
            run = EvaluationRun(
                dataset_id=dataset_id,
                provider=provider.name,
                model=provider.model,
                status="running",
                top_k=top_k,
                document_ids_json=_dump_list(payload.document_ids),
            )
            session.add(run)
            session.flush()
            session.refresh(run)
            run_id = run.id
            run_started_at = run.started_at

        started = time.perf_counter()
        try:
            case_metrics: list[dict[str, float | None]] = []
            results: list[EvaluationCaseResult] = []
            with self.database.session() as session:
                for case in dataset.cases:
                    scope = payload.document_ids or case.expected_document_ids or None
                    answer = self.rag_service.answer_for_evaluation(
                        question=case.question,
                        document_ids=scope,
                        top_k=top_k,
                        provider_name=payload.llm_provider,
                    )
                    case_metric = self._score_case(case, answer)
                    case_metrics.append(case_metric)
                    result = EvaluationResult(
                        run_id=run_id,
                        case_id=case.id,
                        question=case.question,
                        answer=answer.answer,
                        expected_answer=case.expected_answer,
                        sources_json=_dump_json(
                            [source.model_dump(mode="json") for source in answer.sources]
                        ),
                        metrics_json=_dump_json(case_metric),
                        insufficient_context=answer.insufficient_context,
                        latency_ms=answer.latency_ms,
                    )
                    session.add(result)
                    results.append(
                        EvaluationCaseResult(
                            case_id=case.id,
                            question=case.question,
                            answer=answer.answer,
                            expected_answer=case.expected_answer,
                            sources=answer.sources,
                            metrics=case_metric,
                            insufficient_context=answer.insufficient_context,
                            latency_ms=answer.latency_ms,
                        )
                    )

                aggregate = metric_utils.aggregate(case_metrics)
                aggregate["avg_latency_ms"] = round(
                    (time.perf_counter() - started) * 1000 / max(1, len(case_metrics)), 2
                )
                run_entity = session.get(EvaluationRun, run_id)
                assert run_entity is not None
                run_entity.status = "completed"
                run_entity.metrics_json = _dump_json(aggregate)
                run_entity.completed_at = datetime.now(timezone.utc)
                session.flush()

            logger.info(
                "Evaluation run completed",
                extra={
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "cases": len(results),
                    "provider": provider.name,
                },
            )
            return EvaluationRunResponse(
                id=run_id,
                dataset_id=dataset_id,
                dataset_name=dataset.name,
                provider=provider.name,
                model=provider.model,
                status="completed",
                top_k=top_k,
                metrics=EvaluationMetrics.model_validate(aggregate),
                results=results,
                started_at=run_started_at,
                completed_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.exception("Evaluation run failed", extra={"run_id": run_id})
            self._fail_run(run_id, str(exc))
            raise

    def list_runs(
        self, dataset_id: str | None = None, limit: int = 20
    ) -> list[EvaluationRunSummary]:
        limit = max(1, min(limit, 100))
        with self.database.session() as session:
            statement = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit)
            if dataset_id:
                statement = statement.where(EvaluationRun.dataset_id == dataset_id)
            runs = session.scalars(statement).all()
            names = {
                dataset.id: dataset.name
                for dataset in session.scalars(select(EvaluationDataset)).all()
            }
            return [self._run_summary(run, names.get(run.dataset_id, "Unknown dataset")) for run in runs]

    def get_run(self, run_id: str) -> EvaluationRunResponse:
        with self.database.session() as session:
            run = session.get(EvaluationRun, run_id)
            if run is None:
                raise EvaluationRunNotFoundError(f"Evaluation run '{run_id}' was not found.")
            dataset = session.get(EvaluationDataset, run.dataset_id)
            results = [
                EvaluationCaseResult(
                    case_id=result.case_id,
                    question=result.question,
                    answer=result.answer,
                    expected_answer=result.expected_answer,
                    sources=_load_sources(result.sources_json),
                    metrics={
                        str(key): (float(value) if value is not None else None)
                        for key, value in _load_json(result.metrics_json).items()
                    },
                    insufficient_context=result.insufficient_context,
                    latency_ms=result.latency_ms,
                )
                for result in run.results
            ]
            return EvaluationRunResponse(
                id=run.id,
                dataset_id=run.dataset_id,
                dataset_name=dataset.name if dataset else "Unknown dataset",
                provider=run.provider,
                model=run.model,
                status=run.status,
                top_k=run.top_k,
                metrics=EvaluationMetrics.model_validate(_load_json(run.metrics_json)),
                results=results,
                error_message=run.error_message,
                started_at=run.started_at,
                completed_at=run.completed_at,
            )

    # ---------------------------------------------------------------- helpers
    def _score_case(self, case: EvaluationCaseResponse, answer) -> dict[str, float | None]:  # noqa: ANN001
        source_texts = [source.snippet for source in answer.sources]
        return {
            "retrieval_hit": metric_utils.retrieval_hit(
                [source.document_id for source in answer.sources],
                case.expected_document_ids,
            ),
            "citation_present": metric_utils.citation_rate(bool(answer.sources)),
            "keyword_recall": metric_utils.keyword_recall(
                answer.answer, case.expected_keywords
            ),
            "answer_f1": (
                metric_utils.token_f1(answer.answer, case.expected_answer)
                if case.expected_answer
                else None
            ),
            "grounding_score": metric_utils.grounding_score(answer.answer, source_texts),
            "insufficient_context": 1.0 if answer.insufficient_context else 0.0,
            "latency_ms": answer.latency_ms,
        }

    def _fail_run(self, run_id: str, message: str) -> None:
        try:
            with self.database.session() as session:
                run = session.get(EvaluationRun, run_id)
                if run is not None:
                    run.status = "failed"
                    run.error_message = message[:2000]
                    run.completed_at = datetime.now(timezone.utc)
        except Exception:  # pragma: no cover - defensive
            logger.exception("Could not mark evaluation run failed", extra={"run_id": run_id})

    @staticmethod
    def _case_entity(dataset_id: str, case: EvaluationCaseInput) -> EvaluationCase:
        return EvaluationCase(
            dataset_id=dataset_id,
            question=case.question,
            expected_answer=case.expected_answer,
            expected_keywords_json=_dump_list(case.expected_keywords),
            expected_document_ids_json=_dump_list(case.expected_document_ids),
        )

    @staticmethod
    def _case_response(case: EvaluationCase) -> EvaluationCaseResponse:
        return EvaluationCaseResponse(
            id=case.id,
            question=case.question,
            expected_answer=case.expected_answer,
            expected_keywords=_load_list(case.expected_keywords_json),
            expected_document_ids=_load_list(case.expected_document_ids_json),
            created_at=case.created_at,
        )

    def _dataset_detail(self, dataset: EvaluationDataset) -> EvaluationDatasetDetail:
        return EvaluationDatasetDetail(
            id=dataset.id,
            name=dataset.name,
            description=dataset.description,
            case_count=len(dataset.cases),
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
            cases=[self._case_response(case) for case in dataset.cases],
        )

    @staticmethod
    def _run_summary(run: EvaluationRun, dataset_name: str) -> EvaluationRunSummary:
        return EvaluationRunSummary(
            id=run.id,
            dataset_id=run.dataset_id,
            dataset_name=dataset_name,
            provider=run.provider,
            model=run.model,
            status=run.status,
            top_k=run.top_k,
            metrics=EvaluationMetrics.model_validate(_load_json(run.metrics_json)),
            error_message=run.error_message,
            started_at=run.started_at,
            completed_at=run.completed_at,
        )
