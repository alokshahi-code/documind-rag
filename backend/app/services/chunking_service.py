"""Page-aware recursive text chunking using LangChain."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import EmptyDocumentError, ValidationError
from app.services.document_processor import PageText

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""]


@dataclass(frozen=True)
class Chunk:
    """A chunk ready for embedding and vector-store insertion."""

    id: str
    text: str
    metadata: dict[str, Any]


class ChunkingService:
    """Split page-level text into overlapping, metadata-rich chunks.

    Chunks are created over the concatenated document text (so paragraphs may
    cross page boundaries), then mapped back to the page range they cover. This
    preserves accurate citations while keeping chunks semantically coherent.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size < 100:
            raise ValidationError("Chunk size must be at least 100 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValidationError("Chunk overlap must be non-negative and smaller than chunk size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=DEFAULT_SEPARATORS,
            keep_separator=True,
        )

    def chunk_document(
        self,
        *,
        document_id: str,
        filename: str,
        file_type: str,
        embedding_signature: str,
        pages: list[PageText],
    ) -> list[Chunk]:
        """Create deterministic chunks for one document."""
        populated_pages = [page for page in pages if page.text.strip()]
        if not populated_pages:
            raise EmptyDocumentError("The document contains no text to chunk.")

        combined_parts: list[str] = []
        page_ranges: list[tuple[int, int, int]] = []  # start, end, page number
        offset = 0
        for page in populated_pages:
            start = offset
            combined_parts.append(page.text)
            offset += len(page.text)
            page_ranges.append((start, offset, page.page_number))
            # Two newlines separate pages in the combined text.
            offset += 2
        combined_text = "\n\n".join(combined_parts)

        source_document = LangChainDocument(
            page_content=combined_text,
            metadata={"document_id": document_id, "filename": filename},
        )
        split_documents = self._splitter.split_documents([source_document])

        starts = [page_range[0] for page_range in page_ranges]
        chunks: list[Chunk] = []
        for raw_chunk in split_documents:
            text = raw_chunk.page_content.strip()
            if not text:
                continue
            start_index = int(raw_chunk.metadata.get("start_index", 0))
            end_index = start_index + len(raw_chunk.page_content)
            page_numbers = self._pages_for_range(
                start_index, end_index, page_ranges, starts
            )
            chunk_index = len(chunks)
            metadata: dict[str, Any] = {
                "document_id": document_id,
                "filename": filename,
                "file_type": file_type,
                "embedding_signature": embedding_signature,
                "chunk_index": chunk_index,
                "char_start": start_index,
                "char_end": end_index,
                "page_start": page_numbers[0],
                "page_end": page_numbers[-1],
            }
            chunks.append(
                Chunk(id=f"{document_id}:{chunk_index:05d}", text=text, metadata=metadata)
            )

        if not chunks:
            raise EmptyDocumentError("The document produced no usable text chunks.")
        return chunks

    @staticmethod
    def _pages_for_range(
        start: int,
        end: int,
        page_ranges: list[tuple[int, int, int]],
        starts: list[int],
    ) -> list[int]:
        """Map a character range to the pages it overlaps."""
        if not page_ranges:
            return [1]
        first_idx = max(0, bisect.bisect_right(starts, start) - 1)
        pages: list[int] = []
        for page_start, page_end, page_number in page_ranges[first_idx:]:
            if page_start >= end:
                break
            if page_end > start and page_start < end:
                pages.append(page_number)
        if not pages:
            # The range may begin in a separator between pages; use nearest page.
            pages = [page_ranges[first_idx][2]]
        return pages
