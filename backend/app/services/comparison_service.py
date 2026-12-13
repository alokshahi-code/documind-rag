"""Grounded multi-document comparison with real retrieval citations."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone

from sqlalchemy import select

from app.config import Settings
from app.core.exceptions import (
    ComparisonError,
    DocumentNotFoundError,
    ProviderRequestError,
    ValidationError,
)
from app.database.database import Database
from app.database.models import Document
from app.llm.base import LLMProvider
from app.prompts.comparison_prompt import build_comparison_prompt, build_overall_prompt
from app.schemas.chat import SourceReference
from app.schemas.comparison import (
    ComparisonAspect,
    ComparisonDifference,
    ComparisonDocument,
    ComparisonRequest,
    ComparisonResponse,
)
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore, RetrievedChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_ASPECTS = [
    "overall purpose and scope",
    "key facts, figures, and requirements",
    "processes, methods, or procedures",
    "conclusions, outcomes, and recommendations",
]
CITATION_RE = re.compile(r"\[([^\]]+)\]")
_CITATION_PART_RE = re.compile(r"^S\d+$", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ComparisonService:
    """Compare documents aspect by aspect using retrieved evidence only."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        vector_store: ChromaVectorStore,
        embedding_service_getter: Callable[[], EmbeddingService],
        llm_provider_getter: Callable[[str | None], LLMProvider],
    ) -> None:
        self.settings = settings
        self.database = database
        self.vector_store = vector_store
        self._get_embedding_service = embedding_service_getter
        self._get_llm_provider = llm_provider_getter

    # ------------------------------------------------------------------ public
    def compare(self, request: ComparisonRequest) -> ComparisonResponse:
        started = time.perf_counter()
        provider = self._get_llm_provider(request.llm_provider)
        embedding_service = self._get_embedding_service()
        documents, warnings = self._load_documents(request.document_ids)
        if len(documents) < 2:
            raise ValidationError("At least two ready documents are required for comparison.")

        aspects = request.aspects or list(DEFAULT_ASPECTS)
        aspects = aspects[: self.settings.comparison_max_aspects]
        results: list[ComparisonAspect] = []
        findings: list[str] = []

        for aspect in aspects:
            result = self._compare_aspect(
                aspect,
                documents,
                request,
                provider,
                embedding_service,
                warnings,
            )
            results.append(result)
            findings.append(
                json.dumps(
                    {
                        "aspect": result.aspect,
                        "similarities": result.similarities,
                        "differences": [
                            item.model_dump(mode="json") for item in result.differences
                        ],
                        "missing_information": result.missing_information,
                    },
                    ensure_ascii=False,
                )
            )

        overall = self._overall_summary(documents, findings, provider, warnings)
        latency_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Document comparison generated",
            extra={
                "documents": len(documents),
                "aspects": len(results),
                "provider": provider.name,
            },
        )
        return ComparisonResponse(
            documents=[
                ComparisonDocument(
                    document_id=document.id,
                    filename=document.original_filename,
                    page_count=document.page_count,
                )
                for document in documents
            ],
            aspects=results,
            overall_summary=overall,
            provider=provider.name,
            model=provider.model,
            warnings=warnings,
            latency_ms=round(latency_ms, 2),
            generated_at=datetime.now(timezone.utc),
        )

    # ------------------------------------------------------------------ loading
    def _load_documents(self, document_ids: list[str]) -> tuple[list[Document], list[str]]:
        warnings: list[str] = []
        with self.database.session() as session:
            rows = session.scalars(select(Document).where(Document.id.in_(document_ids))).all()
            by_id = {document.id: document for document in rows}
            missing = [document_id for document_id in document_ids if document_id not in by_id]
            if missing:
                raise DocumentNotFoundError(
                    "One or more selected documents were not found.",
                    details={"missing_document_ids": missing},
                )
            ordered: list[Document] = []
            for document_id in document_ids:
                document = by_id[document_id]
                if document.status != "ready":
                    warnings.append(
                        f"'{document.original_filename}' is not ready and was skipped."
                    )
                elif document.embedding_signature != self.settings.embedding_signature:
                    warnings.append(
                        f"'{document.original_filename}' uses a different embedding model "
                        "and was skipped."
                    )
                else:
                    ordered.append(document)
        return ordered, warnings

    # ------------------------------------------------------------------- aspect
    def _compare_aspect(
        self,
        aspect: str,
        documents: list[Document],
        request: ComparisonRequest,
        provider: LLMProvider,
        embedding_service: EmbeddingService,
        warnings: list[str],
    ) -> ComparisonAspect:
        query_vector = embedding_service.embed_query(aspect)
        top_k = request.top_k or self.settings.comparison_top_k
        sources: list[SourceReference] = []
        context_blocks: list[str] = []
        missing: list[str] = []

        for document in documents:
            hits = self.vector_store.search(
                self.settings.embedding_signature,
                query_vector,
                top_k=top_k,
                document_ids=[document.id],
                similarity_threshold=self.settings.similarity_threshold,
            )
            if not hits:
                missing.append(
                    f"No relevant information about '{aspect}' was found in "
                    f"'{document.original_filename}'."
                )
                continue
            context_blocks.append(
                self._context_for_document(document, hits, sources)
            )

        if not context_blocks:
            return ComparisonAspect(
                aspect=aspect,
                missing_information=missing,
            )

        system, user = build_comparison_prompt(
            aspect=aspect,
            documents=[document.original_filename for document in documents],
            context="\n\n".join(context_blocks),
        )
        raw = self._generate(provider, system, user, json_mode=True)
        parsed = self._parse_json(raw)
        if parsed is None:
            warnings.append(
                f"The model returned unstructured analysis for '{aspect}'; "
                "the raw text is preserved below."
            )
            return ComparisonAspect(
                aspect=aspect,
                missing_information=missing,
                sources=sources,
                raw_analysis=raw,
            )

        differences: list[ComparisonDifference] = []
        for item in self._as_list(parsed.get("differences")):
            if isinstance(item, str):
                statement, name = item, ""
            elif isinstance(item, dict):
                statement = str(item.get("statement") or "").strip()
                name = str(item.get("document") or "").strip()
            else:
                continue
            if not statement:
                continue
            document = self._match_document(name, documents)
            if document is None:
                warnings.append(
                    f"The model attributed a finding to an unknown document '{name}'; "
                    f"it was assigned to '{documents[0].original_filename}'."
                )
                document = documents[0]
            differences.append(
                ComparisonDifference(
                    document_id=document.id,
                    filename=document.original_filename,
                    statement=statement,
                    citation_labels=self._cited_labels(statement, sources),
                )
            )

        similarities = [
            text
            for text in (str(item).strip() for item in self._as_list(parsed.get("similarities")))
            if text
        ]
        for item in self._as_list(parsed.get("missing_information")):
            text = str(item).strip()
            if text and text not in missing:
                missing.append(text)

        return ComparisonAspect(
            aspect=aspect,
            similarities=similarities,
            differences=differences,
            missing_information=missing,
            sources=sources,
        )

    def _context_for_document(
        self,
        document: Document,
        hits: list[RetrievedChunk],
        sources: list[SourceReference],
    ) -> str:
        blocks: list[str] = []
        for hit in hits:
            label = f"S{len(sources) + 1}"
            snippet = hit.text.strip()
            sources.append(
                SourceReference(
                    label=label,
                    document_id=document.id,
                    filename=document.original_filename,
                    page_number=hit.page_start,
                    page_end=hit.page_end,
                    chunk_id=hit.id,
                    similarity=round(hit.score, 6),
                    snippet=(snippet[:417].rstrip() + "…") if len(snippet) > 420 else snippet,
                )
            )
            page = (
                f"page {hit.page_start}"
                if hit.page_start and hit.page_end in {None, hit.page_start}
                else f"pages {hit.page_start}-{hit.page_end}"
            )
            blocks.append(
                f"[{label}] File: {document.original_filename}, {page} "
                f"(similarity {hit.score:.2f})\n{snippet}"
            )
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------ overall
    def _overall_summary(
        self,
        documents: list[Document],
        findings: list[str],
        provider: LLMProvider,
        warnings: list[str],
    ) -> str:
        system, user = build_overall_prompt(
            documents=[document.original_filename for document in documents],
            findings=findings,
        )
        try:
            return self._generate(provider, system, user)
        except (ProviderRequestError, ComparisonError) as exc:
            message = getattr(exc, "message", None) or "The overall narrative failed."
            warnings.append(
                "The overall narrative could not be generated; "
                "the per-aspect findings below are complete."
            )
            logger.warning("Overall comparison narrative failed", extra={"error": message})
            return (
                f"Compared {len(documents)} documents across {len(findings)} aspects. "
                "Review the per-aspect similarities, differences, missing information, "
                "and cited sources below."
            )

    # -------------------------------------------------------------------- utils
    @staticmethod
    def _as_list(value: object) -> list[object]:
        return list(value) if isinstance(value, list) else []

    @staticmethod
    def _match_document(name: str, documents: list[Document]) -> Document | None:
        if not name:
            return None
        folded = name.casefold()
        for document in documents:
            if document.original_filename.casefold() == folded:
                return document
        for document in documents:
            if folded in document.original_filename.casefold():
                return document
        return None

    @staticmethod
    def _cited_labels(statement: str, sources: list[SourceReference]) -> list[str]:
        valid = {source.label.upper(): source.label for source in sources}
        labels: list[str] = []
        for match in CITATION_RE.finditer(statement):
            for part in re.split(r"[,;/\s]+", match.group(1)):
                if not _CITATION_PART_RE.match(part):
                    continue
                label = valid.get(part.upper())
                if label and label not in labels:
                    labels.append(label)
        return labels

    @staticmethod
    def _parse_json(raw: str) -> dict[str, object] | None:
        text = _FENCE_RE.sub("", raw.strip()).strip()
        start = text.find("{")
        if start < 0:
            return None
        depth = 0
        in_string = False
        escape = False
        end = -1
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        candidate = text[start:end] if end > start else text[start:]
        for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                parsed = json.loads(attempt)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @staticmethod
    def _generate(
        provider: LLMProvider, system: str, user: str, *, json_mode: bool = False
    ) -> str:
        try:
            if json_mode:
                answer = provider.generate_json(system, user, temperature=0.0).strip()
            else:
                answer = provider.generate(system, user, temperature=0.0).strip()
        except ProviderRequestError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Comparison provider call failed")
            raise ComparisonError("The comparison could not be generated.") from exc
        if not answer:
            raise ComparisonError("The provider returned an empty comparison.")
        return answer
