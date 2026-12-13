"""Retrieval-augmented generation orchestration."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select

from app.config import Settings
from app.core.exceptions import (
    DocumentNotFoundError,
    ProviderRequestError,
    ValidationError,
)
from app.database.database import Database
from app.database.models import Document
from app.llm.base import LLMProvider
from app.prompts.rag_prompt import (
    CITATION_FOOTER_PREFIX,
    INSUFFICIENT_CONTEXT_ANSWER,
    build_history_block,
    build_rag_prompt,
)
from app.schemas.chat import (
    ChatResponse,
    QueryRequest,
    RetrievedChunk,
    SourceReference,
)
from app.services.chat_history_service import ChatHistoryService
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore, RetrievedChunk as VectorHit
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Models occasionally rephrase the required not-found answer. Normalise any
# common variant back to the exact fallback so behaviour stays predictable.
INSUFFICIENT_ANSWER_RE = re.compile(
    r"(?:could not|couldn't|unable to)\s+find\s+(?:sufficient|any|the relevant)\s+information"
    r"|(?:information|answer|details?)[^.\n]{0,80}\b(?:was|were|could)\s+not\s+(?:be\s+)?found"
    r"|not\s+found\s+in\s+the\s+(?:uploaded|provided|indexed)\s+documents?"
    r"|(?:documents?|context)[^.\n]{0,40}\b(?:do not|does not)\s+contain",
    re.IGNORECASE,
)


@dataclass
class PreparedRAG:
    """Everything needed to generate (or stream) an answer."""

    question: str
    session_id: str
    provider: LLMProvider
    sources: list[SourceReference]
    hits: list[VectorHit]
    system_prompt: str
    user_prompt: str
    warnings: list[str] = field(default_factory=list)
    insufficient_context: bool = False
    debug: bool = False
    started_at: float = field(default_factory=time.perf_counter)


@dataclass
class EvaluationAnswer:
    """A grounded answer produced without creating chat-history records."""

    answer: str
    sources: list[SourceReference]
    insufficient_context: bool
    warnings: list[str]
    latency_ms: float


class RAGService:
    """Grounded question answering over indexed documents."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        vector_store: ChromaVectorStore,
        embedding_service_getter: Callable[[], EmbeddingService],
        llm_provider_getter: Callable[[str | None], LLMProvider],
        chat_history: ChatHistoryService,
    ) -> None:
        self.settings = settings
        self.database = database
        self.vector_store = vector_store
        self._get_embedding_service = embedding_service_getter
        self._get_llm_provider = llm_provider_getter
        self.chat_history = chat_history

    # ------------------------------------------------------------------ scope
    def provider_for(self, name: str | None = None) -> LLMProvider:
        """Return the configured or overridden provider instance."""
        return self._get_llm_provider(name)

    def _resolve_scope(
        self, document_ids: list[str] | None
    ) -> tuple[list[str] | None, list[str], bool]:
        """Validate document filters against readiness and embedding space.

        Returns ``(allowed_ids, warnings, scope_is_empty)``.
        """
        warnings: list[str] = []
        current_signature = self.settings.embedding_signature
        with self.database.session() as session:
            if document_ids:
                documents = session.scalars(
                    select(Document).where(Document.id.in_(document_ids))
                ).all()
                by_id = {document.id: document for document in documents}
                unknown = [document_id for document_id in document_ids if document_id not in by_id]
                if unknown:
                    raise DocumentNotFoundError(
                        "One or more selected documents were not found.",
                        details={"missing_document_ids": unknown},
                    )
                allowed: list[str] = []
                for document_id in document_ids:
                    document = by_id[document_id]
                    if document.status != "ready":
                        warnings.append(
                            f"'{document.original_filename}' is not ready and was skipped."
                        )
                    elif document.embedding_signature != current_signature:
                        warnings.append(
                            f"'{document.original_filename}' was indexed with a different "
                            "embedding model and was skipped. Re-upload it to use the current model."
                        )
                    else:
                        allowed.append(document_id)
                return allowed, warnings, len(allowed) == 0

            ready_total = session.scalar(
                select(func.count(Document.id)).where(Document.status == "ready")
            ) or 0
            compatible_total = session.scalar(
                select(func.count(Document.id)).where(
                    Document.status == "ready",
                    Document.embedding_signature == current_signature,
                )
            ) or 0
            if ready_total > compatible_total:
                warnings.append(
                    f"{ready_total - compatible_total} document(s) indexed with a different "
                    "embedding model were excluded from retrieval."
                )
            return None, warnings, compatible_total == 0

    # ------------------------------------------------------------------ prepare
    def prepare(self, request: QueryRequest) -> PreparedRAG:
        """Validate, retrieve, and build the grounded prompt."""
        question = request.question.strip()
        if not question:
            raise ValidationError("Question must not be empty.")

        provider = self._get_llm_provider(request.llm_provider)
        session = self.chat_history.ensure_session(request.session_id, question)
        history = (
            self.chat_history.history_for_prompt(
                session.id, self.settings.chat_history_max_turns
            )
            if self.settings.include_chat_history
            else []
        )

        prepared = self._prepare_core(
            question=question,
            session_id=session.id,
            provider=provider,
            document_ids=request.document_ids,
            top_k=request.top_k or self.settings.top_k,
            threshold=(
                request.similarity_threshold
                if request.similarity_threshold is not None
                else self.settings.similarity_threshold
            ),
            debug=request.debug,
        )

        if not prepared.insufficient_context:
            history_block = build_history_block(history)
            if history_block:
                prepared.user_prompt = f"{history_block}\n\n{prepared.user_prompt}"
        return prepared

    def _prepare_core(
        self,
        *,
        question: str,
        session_id: str,
        provider: LLMProvider,
        document_ids: list[str] | None,
        top_k: int,
        threshold: float | None,
        debug: bool,
    ) -> PreparedRAG:
        """Run scope validation, retrieval, and prompt construction."""
        allowed_ids, warnings, scope_empty = self._resolve_scope(document_ids)
        if scope_empty:
            return self._insufficient(
                question=question,
                session_id=session_id,
                provider=provider,
                warnings=warnings,
                debug=debug,
                hits=[],
                sources=[],
            )

        embedding_service = self._get_embedding_service()
        query_vector = embedding_service.embed_query(question)
        hits = self.vector_store.search(
            self.settings.embedding_signature,
            query_vector,
            top_k=top_k,
            document_ids=allowed_ids,
            similarity_threshold=threshold,
        )

        if not hits:
            return self._insufficient(
                question=question,
                session_id=session_id,
                provider=provider,
                warnings=warnings,
                debug=debug,
                hits=[],
                sources=[],
            )

        sources, context_hits = self._build_sources(hits)
        context = self._build_context(context_hits, sources)
        system_prompt = build_rag_prompt(context=context, question=question)
        user_instruction = (
            "Answer the user's question now using only the retrieved context above. "
            "Cite every claim with source labels such as [S1]. If the context is "
            "insufficient, use the required not-found response."
        )
        return PreparedRAG(
            question=question,
            session_id=session_id,
            provider=provider,
            sources=sources,
            hits=context_hits,
            system_prompt=system_prompt,
            user_prompt=user_instruction,
            warnings=warnings,
            insufficient_context=False,
            debug=debug,
        )

    def answer_for_evaluation(
        self,
        *,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        provider_name: str | None = None,
    ) -> EvaluationAnswer:
        """Answer a question without creating sessions or messages.

        Used by the evaluation dashboard so test runs never pollute real chat
        history while still exercising the production retrieval and grounding
        pipeline.
        """
        started = time.perf_counter()
        provider = self._get_llm_provider(provider_name)
        prepared = self._prepare_core(
            question=question.strip(),
            session_id="",
            provider=provider,
            document_ids=document_ids,
            top_k=top_k or self.settings.top_k,
            threshold=self.settings.similarity_threshold,
            debug=False,
        )
        if prepared.insufficient_context:
            answer, insufficient = INSUFFICIENT_CONTEXT_ANSWER, True
        else:
            raw_answer = provider.generate(prepared.system_prompt, prepared.user_prompt)
            answer, insufficient = self._decorate_answer(raw_answer, prepared.sources)
        latency_ms = (time.perf_counter() - started) * 1000
        return EvaluationAnswer(
            answer=answer,
            sources=prepared.sources,
            insufficient_context=insufficient,
            warnings=prepared.warnings,
            latency_ms=round(latency_ms, 2),
        )

    def _insufficient(
        self,
        *,
        question: str,
        session_id: str,
        provider: LLMProvider,
        warnings: list[str],
        debug: bool,
        hits: list[VectorHit],
        sources: list[SourceReference],
    ) -> PreparedRAG:
        return PreparedRAG(
            question=question,
            session_id=session_id,
            provider=provider,
            sources=sources,
            hits=hits,
            system_prompt="",
            user_prompt="",
            warnings=warnings,
            insufficient_context=True,
            debug=debug,
        )

    def _build_sources(
        self, hits: list[VectorHit]
    ) -> tuple[list[SourceReference], list[VectorHit]]:
        """Create citation records while respecting the context character budget."""
        sources: list[SourceReference] = []
        kept_hits: list[VectorHit] = []
        used_chars = 0
        for hit in hits:
            if used_chars + len(hit.text) > self.settings.max_context_chars and kept_hits:
                break
            label = f"S{len(sources) + 1}"
            snippet = hit.text.strip()
            if len(snippet) > 420:
                snippet = snippet[:417].rstrip() + "…"
            sources.append(
                SourceReference(
                    label=label,
                    document_id=hit.document_id,
                    filename=hit.filename,
                    page_number=hit.page_start,
                    page_end=hit.page_end,
                    chunk_id=hit.id,
                    similarity=round(hit.score, 6),
                    snippet=snippet,
                )
            )
            kept_hits.append(hit)
            used_chars += len(hit.text)
        return sources, kept_hits

    @staticmethod
    def _page_label(source: SourceReference) -> str:
        if source.page_number is None:
            return ""
        if source.page_end and source.page_end != source.page_number:
            return f", pages {source.page_number}-{source.page_end}"
        return f", page {source.page_number}"

    def _build_context(
        self, hits: list[VectorHit], sources: list[SourceReference]
    ) -> str:
        blocks: list[str] = []
        for hit, source in zip(hits, sources):
            page = self._page_label(source)
            blocks.append(
                f"[{source.label}] File: {source.filename}{page} "
                f"(similarity {source.similarity:.2f})\n{hit.text.strip()}"
            )
        return "\n\n".join(blocks)

    # ----------------------------------------------------------------- finalize
    def _decorate_answer(self, answer: str, sources: list[SourceReference]) -> tuple[str, bool]:
        """Detect the not-found response and guarantee filename attribution."""
        normalized = answer.strip()
        insufficient = bool(INSUFFICIENT_ANSWER_RE.search(normalized))
        if insufficient:
            return INSUFFICIENT_CONTEXT_ANSWER, True
        if not sources:
            return normalized, False

        filenames = {source.filename.lower() for source in sources}
        if not any(filename in normalized.lower() for filename in filenames):
            citations: list[str] = []
            seen: set[tuple[str, int | None]] = set()
            for source in sources:
                key = (source.filename, source.page_number)
                if key in seen:
                    continue
                seen.add(key)
                page = self._page_label(source).lstrip(", ")
                citations.append(f"{source.filename} ({page})" if page else source.filename)
            normalized = (
                normalized.rstrip()
                + "\n\n"
                + CITATION_FOOTER_PREFIX
                + "; ".join(citations)
            )
        return normalized, False

    def _debug_payload(self, prepared: PreparedRAG) -> list[RetrievedChunk] | None:
        if not prepared.debug:
            return None
        return [
            RetrievedChunk(
                rank=index,
                chunk_id=hit.id,
                document_id=hit.document_id,
                filename=hit.filename,
                page_number=hit.page_start,
                page_end=hit.page_end,
                similarity=hit.score,
                text=hit.text,
            )
            for index, hit in enumerate(prepared.hits, start=1)
        ]

    def _persist(
        self,
        prepared: PreparedRAG,
        *,
        answer: str,
        insufficient: bool,
        latency_ms: float,
    ) -> str:
        return self.chat_history.save_exchange(
            session_id=prepared.session_id,
            question=prepared.question,
            answer=answer,
            sources=prepared.sources,
            retrieval=self._debug_payload(prepared),
            provider=prepared.provider.name,
            model=prepared.provider.model,
            latency_ms=round(latency_ms, 2),
            insufficient_context=insufficient,
        )

    def answer(self, request: QueryRequest) -> ChatResponse:
        """Run the full non-streaming RAG pipeline."""
        prepared = self.prepare(request)

        if prepared.insufficient_context:
            answer = INSUFFICIENT_CONTEXT_ANSWER
            latency_ms = (time.perf_counter() - prepared.started_at) * 1000
            message_id = self._persist(
                prepared, answer=answer, insufficient=True, latency_ms=latency_ms
            )
            return self._response(
                prepared,
                answer=answer,
                insufficient=True,
                latency_ms=latency_ms,
                message_id=message_id,
            )

        raw_answer = prepared.provider.generate(
            prepared.system_prompt, prepared.user_prompt
        )
        answer, insufficient = self._decorate_answer(raw_answer, prepared.sources)
        latency_ms = (time.perf_counter() - prepared.started_at) * 1000
        message_id = self._persist(
            prepared, answer=answer, insufficient=insufficient, latency_ms=latency_ms
        )
        return self._response(
            prepared,
            answer=answer,
            insufficient=insufficient,
            latency_ms=latency_ms,
            message_id=message_id,
        )

    def _response(
        self,
        prepared: PreparedRAG,
        *,
        answer: str,
        insufficient: bool,
        latency_ms: float,
        message_id: str,
    ) -> ChatResponse:
        return ChatResponse(
            answer=answer,
            sources=prepared.sources,
            session_id=prepared.session_id,
            message_id=message_id,
            provider=prepared.provider.name,
            model=prepared.provider.model,
            insufficient_context=insufficient,
            warnings=prepared.warnings,
            retrieval=self._debug_payload(prepared),
            latency_ms=round(latency_ms, 2),
            created_at=datetime.now(timezone.utc),
        )

    # ------------------------------------------------------------------ streaming
    def stream(self, request: QueryRequest) -> Iterator[dict[str, Any]]:
        """Prepare and yield SSE-ready events for streaming responses."""
        prepared = self.prepare(request)
        yield from self.stream_prepared(prepared)

    def stream_prepared(self, prepared: PreparedRAG) -> Iterator[dict[str, Any]]:
        """Yield events for an already-prepared query.

        Events: ``sources``, ``token``, ``done``, ``error``.
        """
        yield {
            "event": "sources",
            "data": {
                "session_id": prepared.session_id,
                "sources": [source.model_dump(mode="json") for source in prepared.sources],
                "warnings": prepared.warnings,
                "provider": prepared.provider.name,
                "model": prepared.provider.model,
                "insufficient_context": prepared.insufficient_context,
            },
        }

        if prepared.insufficient_context:
            yield {"event": "token", "data": {"text": INSUFFICIENT_CONTEXT_ANSWER}}
            latency_ms = (time.perf_counter() - prepared.started_at) * 1000
            message_id = self._persist(
                prepared, answer=INSUFFICIENT_CONTEXT_ANSWER, insufficient=True, latency_ms=latency_ms
            )
            yield {
                "event": "done",
                "data": {
                    "message_id": message_id,
                    "session_id": prepared.session_id,
                    "insufficient_context": True,
                    "latency_ms": round(latency_ms, 2),
                    "sources": [],
                },
            }
            return

        chunks: list[str] = []
        try:
            for token in prepared.provider.stream(
                prepared.system_prompt, prepared.user_prompt
            ):
                if not token:
                    continue
                chunks.append(token)
                yield {"event": "token", "data": {"text": token}}
        except ProviderRequestError as exc:
            logger.exception("Streaming generation failed")
            yield {"event": "error", "data": {"message": exc.message}}
            return

        raw_answer = "".join(chunks)
        base_answer = raw_answer.strip()
        answer, insufficient = self._decorate_answer(raw_answer, prepared.sources)
        # Citation footers and normalisation happen after generation; stream the
        # suffix so the client's concatenated text exactly matches the answer.
        if answer.startswith(base_answer):
            suffix = answer[len(base_answer) :]
            if suffix:
                yield {"event": "token", "data": {"text": suffix}}

        latency_ms = (time.perf_counter() - prepared.started_at) * 1000
        message_id = self._persist(
            prepared, answer=answer, insufficient=insufficient, latency_ms=latency_ms
        )
        yield {
            "event": "done",
            "data": {
                "message_id": message_id,
                "session_id": prepared.session_id,
                "answer": answer,
                "insufficient_context": insufficient,
                "latency_ms": round(latency_ms, 2),
                "sources": [source.model_dump(mode="json") for source in prepared.sources],
                "retrieval": (
                    [chunk.model_dump(mode="json") for chunk in self._debug_payload(prepared) or []]
                    if prepared.debug
                    else None
                ),
                "warnings": prepared.warnings,
            },
        }
