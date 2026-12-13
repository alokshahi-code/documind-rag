"""Chunking behaviour tests."""

from __future__ import annotations

import pytest

from app.core.exceptions import EmptyDocumentError, ValidationError
from app.services.chunking_service import ChunkingService
from app.services.document_processor import PageText


def test_chunks_preserve_metadata_and_page_numbers() -> None:
    service = ChunkingService(chunk_size=180, chunk_overlap=40)
    pages = [
        PageText(1, "Refund policy. " + "Customers can request refunds within 30 days. " * 5),
        PageText(2, "Shipping policy. " + "Standard shipping takes five business days. " * 5),
    ]
    chunks = service.chunk_document(
        document_id="doc-1",
        filename="handbook.pdf",
        file_type="pdf",
        embedding_signature="gemini:model",
        pages=pages,
    )
    assert len(chunks) >= 2
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    for index, chunk in enumerate(chunks):
        assert chunk.metadata["document_id"] == "doc-1"
        assert chunk.metadata["filename"] == "handbook.pdf"
        assert chunk.metadata["file_type"] == "pdf"
        assert chunk.metadata["embedding_signature"] == "gemini:model"
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["page_start"] <= chunk.metadata["page_end"]
        assert chunk.metadata["page_start"] in {1, 2}
        assert chunk.metadata["char_end"] > chunk.metadata["char_start"]
        assert chunk.text
    assert any(chunk.metadata["page_start"] == 2 for chunk in chunks)


def test_chunk_size_is_respected() -> None:
    service = ChunkingService(chunk_size=200, chunk_overlap=50)
    pages = [PageText(1, ("word " * 400).strip())]
    chunks = service.chunk_document(
        document_id="doc-2",
        filename="long.txt",
        file_type="txt",
        embedding_signature="openai:model",
        pages=pages,
    )
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert len(chunks) > 5


def test_empty_pages_are_ignored() -> None:
    service = ChunkingService(chunk_size=200, chunk_overlap=20)
    chunks = service.chunk_document(
        document_id="doc-3",
        filename="mixed.pdf",
        file_type="pdf",
        embedding_signature="gemini:model",
        pages=[PageText(1, ""), PageText(2, "Actual content here."), PageText(3, "   ")],
    )
    assert len(chunks) == 1
    assert chunks[0].metadata["page_start"] == 2
    assert chunks[0].metadata["page_end"] == 2


def test_all_empty_pages_raise() -> None:
    service = ChunkingService()
    with pytest.raises(EmptyDocumentError):
        service.chunk_document(
            document_id="doc-4",
            filename="blank.pdf",
            file_type="pdf",
            embedding_signature="gemini:model",
            pages=[PageText(1, ""), PageText(2, " ")],
        )


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(50, 10), (1000, 1000), (1000, 1200), (1000, -1)],
)
def test_invalid_chunk_configuration(size: int, overlap: int) -> None:
    with pytest.raises(ValidationError):
        ChunkingService(size, overlap)
