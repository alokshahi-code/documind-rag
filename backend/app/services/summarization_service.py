"""Grounded document summarization with page, section, and multi-document modes."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select

from app.config import Settings
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    ProviderRequestError,
    SummarizationError,
    ValidationError,
)
from app.database.database import Database
from app.database.models import Document
from app.llm.base import LLMProvider
from app.prompts.summary_prompt import build_reduction_prompt, build_summary_prompt
from app.schemas.summary import (
    SummaryDocumentInfo,
    SummaryRequest,
    SummaryResponse,
    SummarySection,
)
from app.services.document_processor import PageText
from app.services.document_service import DocumentService
from app.utils.logger import get_logger

logger = get_logger(__name__)

_HEADING_NUMBER = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+\S")
_MAX_SECTIONS = 12
_MAX_REDUCTION_ROUNDS = 4


@dataclass
class _SourceGroup:
    label: str
    page_start: int | None
    page_end: int | None
    text: str


class SummarizationService:
    """Generate cited summaries while keeping every claim in the documents."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        document_service: DocumentService,
        llm_provider_getter: Callable[[str | None], LLMProvider],
    ) -> None:
        self.settings = settings
        self.database = database
        self.document_service = document_service
        self._get_llm_provider = llm_provider_getter

    # ------------------------------------------------------------------ public
    def summarize(self, request: SummaryRequest) -> SummaryResponse:
        started = time.perf_counter()
        provider = self._get_llm_provider(request.llm_provider)
        documents, warnings = self._load_documents(request.document_ids)

        sections: list[SummarySection] = []
        document_info: list[SummaryDocumentInfo] = []
        for document in documents:
            pages = self._pages_for(document, request, warnings)
            if not pages:
                continue
            document_info.append(
                SummaryDocumentInfo(
                    document_id=document.id,
                    filename=document.original_filename,
                    page_count=document.page_count,
                    pages_summarized=len(pages),
                )
            )
            groups = self._groups_for(document, pages, request.granularity)
            for group in groups:
                summary = self._summarize_text(
                    group.text,
                    label=f"{document.original_filename} · {group.label}",
                    style=request.style,
                    provider=provider,
                )
                sections.append(
                    SummarySection(
                        label=group.label,
                        document_id=document.id,
                        filename=document.original_filename,
                        page_start=group.page_start,
                        page_end=group.page_end,
                        summary=summary,
                    )
                )

        if not sections:
            raise ValidationError(
                "No readable text was available for the selected documents.",
                details={"warnings": warnings},
            )

        if len(sections) == 1:
            overall = sections[0].summary
        else:
            overall = self._reduce(
                [section.summary for section in sections],
                label="all selected documents",
                style=request.style,
                provider=provider,
            )

        latency_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Document summary generated",
            extra={
                "documents": len(document_info),
                "sections": len(sections),
                "style": request.style,
                "granularity": request.granularity,
            },
        )
        return SummaryResponse(
            summary=overall,
            style=request.style,
            granularity=request.granularity,
            documents=document_info,
            sections=sections,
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
                    continue
                ordered.append(document)
        if not ordered:
            raise ValidationError("None of the selected documents are ready to summarize.")
        return ordered, warnings

    def _pages_for(
        self, document: Document, request: SummaryRequest, warnings: list[str]
    ) -> list[PageText]:
        try:
            pages = self.document_service.get_pages(document.id)
        except DocumentProcessingError as exc:
            warnings.append(f"'{document.original_filename}' could not be read: {exc.message}")
            return []
        if request.page_start is not None and request.page_end is not None:
            pages = [
                page
                for page in pages
                if request.page_start <= page.page_number <= request.page_end
            ]
            if not pages:
                raise ValidationError(
                    f"The requested page range does not exist in '{document.original_filename}'."
                )
        return [page for page in pages if page.text.strip()]

    # ----------------------------------------------------------------- grouping
    def _groups_for(
        self, document: Document, pages: list[PageText], granularity: str
    ) -> list[_SourceGroup]:
        if granularity == "section":
            sections = self._detect_sections(pages)
            if len(sections) >= 2:
                return self._limit_sections(sections)
            return self._page_groups(pages)
        if granularity == "page":
            return self._page_groups(pages)
        # document and multi both summarize the whole document here.
        text = self._join_pages(pages)
        return [
            _SourceGroup(
                label=f"pages {pages[0].page_number}-{pages[-1].page_number}"
                if pages[0].page_number != pages[-1].page_number
                else f"page {pages[0].page_number}",
                page_start=pages[0].page_number,
                page_end=pages[-1].page_number,
                text=text,
            )
        ]

    def _page_groups(self, pages: list[PageText]) -> list[_SourceGroup]:
        size = max(1, self.settings.summary_pages_per_group)
        groups: list[_SourceGroup] = []
        for start in range(0, len(pages), size):
            chunk = pages[start : start + size]
            first, last = chunk[0].page_number, chunk[-1].page_number
            groups.append(
                _SourceGroup(
                    label=f"pages {first}-{last}" if first != last else f"page {first}",
                    page_start=first,
                    page_end=last,
                    text=self._join_pages(chunk),
                )
            )
        return groups

    @staticmethod
    def _join_pages(pages: list[PageText]) -> str:
        return "\n\n".join(
            f"[Page {page.page_number}]\n{page.text.strip()}" for page in pages
        )

    def _detect_sections(self, pages: list[PageText]) -> list[_SourceGroup]:
        sections: list[_SourceGroup] = []
        current_label: str | None = None
        current_pages: list[int] = []
        buffer: list[str] = []

        def flush() -> None:
            nonlocal buffer, current_label, current_pages
            text = "\n".join(buffer).strip()
            if text:
                sections.append(
                    _SourceGroup(
                        label=current_label or "document body",
                        page_start=min(current_pages) if current_pages else None,
                        page_end=max(current_pages) if current_pages else None,
                        text=text,
                    )
                )
            buffer = []

        for page in pages:
            for line in page.text.splitlines():
                stripped = line.strip()
                if self._is_heading(stripped):
                    flush()
                    current_label = stripped[:120]
                    current_pages = [page.page_number]
                    buffer = [stripped]
                elif stripped:
                    buffer.append(stripped)
                    current_pages.append(page.page_number)
        flush()
        return [section for section in sections if len(section.text) >= 40]

    @staticmethod
    def _is_heading(line: str) -> bool:
        if not line or len(line) > 80:
            return False
        if line.startswith("#"):
            return True
        if _HEADING_NUMBER.match(line):
            return True
        if line.endswith((".", ",", ";", ":")):
            return False
        letters = [char for char in line if char.isalpha()]
        if len(letters) < 2:
            return False
        words = line.split()
        if len(words) > 9:
            return False
        upper_ratio = sum(char.isupper() for char in letters) / len(letters)
        title_ratio = sum(word[0].isupper() for word in words if word) / max(1, len(words))
        return upper_ratio > 0.8 or title_ratio >= 0.8

    def _limit_sections(self, sections: list[_SourceGroup]) -> list[_SourceGroup]:
        if len(sections) <= _MAX_SECTIONS:
            return sections
        group_size = (len(sections) + _MAX_SECTIONS - 1) // _MAX_SECTIONS
        limited: list[_SourceGroup] = []
        for start in range(0, len(sections), group_size):
            chunk = sections[start : start + group_size]
            limited.append(
                _SourceGroup(
                    label=f"{chunk[0].label} – {chunk[-1].label}"[:180],
                    page_start=chunk[0].page_start,
                    page_end=chunk[-1].page_end,
                    text="\n\n".join(section.text for section in chunk),
                )
            )
        return limited[:_MAX_SECTIONS]

    # ------------------------------------------------------------- generation
    def _summarize_text(
        self, text: str, *, label: str, style: str, provider: LLMProvider
    ) -> str:
        if len(text) <= self.settings.summary_max_input_chars:
            system, user = build_summary_prompt(text=text, label=label, style=style)
            return self._generate(provider, system, user)
        chunks = self._split_text(text, self.settings.summary_chunk_chars)
        partials = [
            self._generate(
                provider,
                *build_summary_prompt(
                    text=chunk,
                    label=f"{label} (part {index} of {len(chunks)})",
                    style=style,
                ),
            )
            for index, chunk in enumerate(chunks, start=1)
        ]
        return self._reduce(partials, label=label, style=style, provider=provider)

    def _reduce(
        self, partials: list[str], *, label: str, style: str, provider: LLMProvider
    ) -> str:
        current = [part for part in partials if part.strip()]
        if not current:
            raise SummarizationError("The provider returned no summary text.")
        if len(current) == 1:
            return current[0]
        rounds = 0
        while len(current) > 1 and rounds < _MAX_REDUCTION_ROUNDS:
            total = sum(len(part) for part in current)
            if len(current) <= 3 and total <= self.settings.summary_max_input_chars:
                break
            groups: list[list[str]] = []
            bucket: list[str] = []
            size = 0
            for part in current:
                if bucket and size + len(part) > self.settings.summary_chunk_chars:
                    groups.append(bucket)
                    bucket, size = [], 0
                bucket.append(part)
                size += len(part)
            if bucket:
                groups.append(bucket)
            if len(groups) == len(current):
                # The provider returned unusually large summaries; force one pass.
                groups = [current[index : index + 2] for index in range(0, len(current), 2)]
            current = [
                self._generate(
                    provider,
                    *build_reduction_prompt(partials=group, label=label, style=style),
                )
                for group in groups
            ]
            rounds += 1
        if len(current) == 1:
            return current[0]
        return self._generate(
            provider,
            *build_reduction_prompt(partials=current, label=label, style=style),
        )

    @staticmethod
    def _split_text(text: str, limit: int) -> list[str]:
        paragraphs = [part for part in text.split("\n\n") if part.strip()]
        chunks: list[str] = []
        bucket: list[str] = []
        size = 0
        for paragraph in paragraphs:
            if len(paragraph) > limit:
                if bucket:
                    chunks.append("\n\n".join(bucket))
                    bucket, size = [], 0
                for start in range(0, len(paragraph), limit):
                    chunks.append(paragraph[start : start + limit])
                continue
            if bucket and size + len(paragraph) > limit:
                chunks.append("\n\n".join(bucket))
                bucket, size = [], 0
            bucket.append(paragraph)
            size += len(paragraph) + 2
        if bucket:
            chunks.append("\n\n".join(bucket))
        return chunks or [text[:limit]]

    def _generate(self, provider: LLMProvider, system: str, user: str) -> str:
        try:
            answer = provider.generate(system, user, temperature=0.0).strip()
        except ProviderRequestError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Summarization provider call failed")
            raise SummarizationError("The summary could not be generated.") from exc
        if not answer:
            raise SummarizationError("The provider returned an empty summary.")
        return answer
