"""Cached page-level document text for previews, summaries, and comparisons."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import delete, select

from app.config import Settings
from app.core.exceptions import DocumentNotFoundError, DocumentProcessingError
from app.database.database import Database
from app.database.models import Document, DocumentPage
from app.services.document_processor import PageText, extract_document
from app.utils.logger import get_logger

logger = get_logger(__name__)


class PageTextService:
    """Store and retrieve cleaned page text extracted from stored uploads."""

    def __init__(self, database: Database, settings: Settings) -> None:
        self.database = database
        self.settings = settings

    # ------------------------------------------------------------------ writes
    def save_pages(self, document_id: str, pages: list[PageText]) -> None:
        """Replace the cached pages for a document atomically."""
        with self.database.session() as session:
            session.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
            session.add_all(
                [
                    DocumentPage(
                        document_id=document_id,
                        page_number=page.page_number,
                        text=page.text,
                    )
                    for page in pages
                ]
            )

    # ------------------------------------------------------------------- reads
    def get_pages(self, document_id: str, *, refresh: bool = False) -> list[PageText]:
        """Return cached pages, lazily re-extracting from the stored file.

        Documents ingested before the page cache existed are upgraded on first
        use. A missing stored file produces a typed processing error instead of
        leaking filesystem details.
        """
        with self.database.session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
            if not refresh:
                rows = session.scalars(
                    select(DocumentPage)
                    .where(DocumentPage.document_id == document_id)
                    .order_by(DocumentPage.page_number)
                ).all()
                if rows:
                    return [PageText(page_number=row.page_number, text=row.text) for row in rows]

        path = Path(document.file_path)
        if not path.is_file():
            raise DocumentProcessingError(
                "The stored file for this document is missing, so its page text cannot be read."
            )
        try:
            extraction = extract_document(path, document.file_type)
        except DocumentProcessingError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Lazy page extraction failed", extra={"document_id": document_id})
            raise DocumentProcessingError(
                "The document page text could not be extracted."
            ) from exc

        self.save_pages(document_id, extraction.pages)
        logger.info(
            "Cached document pages",
            extra={"document_id": document_id, "pages": extraction.page_count},
        )
        return extraction.pages

    def preview(
        self,
        document_id: str,
        *,
        page: int | None = None,
        max_pages: int = 5,
        max_chars: int = 5000,
        highlight: str | None = None,
    ) -> tuple[Document, list[PageText], list[dict[str, int]], bool]:
        """Return a bounded preview and optional highlight offsets.

        Returns ``(document, pages, highlights, truncated)``. Highlight offsets
        are character indices into the returned page text.
        """
        with self.database.session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

        pages = self.get_pages(document_id)
        selected = pages
        if page is not None:
            selected = [item for item in pages if item.page_number == page]
            if not selected:
                raise DocumentProcessingError(
                    f"Page {page} does not exist in this document."
                )
        else:
            selected = selected[: max(1, max_pages)]

        needle = (highlight or "").strip()[:200].casefold()
        highlights: list[dict[str, int]] = []
        rendered: list[PageText] = []
        truncated = len(pages) > len(selected)
        for item in selected:
            text = item.text
            if len(text) > max_chars:
                text = text[: max_chars - 1].rstrip() + "…"
                truncated = True
            rendered.append(PageText(page_number=item.page_number, text=text))
            if needle:
                haystack = text.casefold()
                start = 0
                while len(highlights) < 40:
                    index = haystack.find(needle, start)
                    if index < 0:
                        break
                    highlights.append(
                        {
                            "page_number": item.page_number,
                            "start": index,
                            "end": index + len(needle),
                        }
                    )
                    start = index + max(1, len(needle))

        return document, rendered, highlights, truncated
