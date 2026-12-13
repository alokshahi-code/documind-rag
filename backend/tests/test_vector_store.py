"""ChromaDB adapter tests."""

from __future__ import annotations

import pytest

from app.services.vector_store import ChromaVectorStore


@pytest.fixture
def store(tmp_path) -> ChromaVectorStore:
    return ChromaVectorStore(tmp_path / "chroma")


def _add(store: ChromaVectorStore, signature: str = "test:sig") -> None:
    store.add_chunks(
        signature,
        ids=["a", "b", "c"],
        texts=["refund policy thirty days", "shipping takes five days", "warranty covers one year"],
        metadatas=[
            {
                "document_id": "doc-a",
                "filename": "a.txt",
                "file_type": "txt",
                "page_start": 1,
                "page_end": 1,
            },
            {
                "document_id": "doc-a",
                "filename": "a.txt",
                "file_type": "txt",
                "page_start": 2,
                "page_end": 2,
            },
            {
                "document_id": "doc-b",
                "filename": "b.pdf",
                "file_type": "pdf",
                "page_start": 5,
                "page_end": 6,
            },
        ],
        embeddings=[[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 1.0, 0.0]],
    )


def test_add_search_and_scores(store) -> None:
    _add(store)
    assert store.count("test:sig") == 3
    hits = store.search("test:sig", [1.0, 0.0, 0.0], top_k=2)
    assert [hit.id for hit in hits] == ["a", "b"]
    assert hits[0].score >= hits[1].score
    assert hits[0].filename == "a.txt"
    assert hits[0].page_start == 1
    assert hits[0].rank == 1


def test_search_document_and_type_filters(store) -> None:
    _add(store)
    hits = store.search("test:sig", [1.0, 0.0, 0.0], top_k=5, document_ids=["doc-b"])
    assert [hit.id for hit in hits] == ["c"]
    hits = store.search("test:sig", [1.0, 0.0, 0.0], top_k=5, file_types=["txt"])
    assert {hit.id for hit in hits} == {"a", "b"}


def test_threshold_filters_low_similarity(store) -> None:
    _add(store)
    hits = store.search("test:sig", [1.0, 0.0, 0.0], top_k=5, similarity_threshold=0.99)
    assert [hit.id for hit in hits] == ["a"]


def test_upsert_is_idempotent(store) -> None:
    _add(store)
    _add(store)
    assert store.count("test:sig") == 3


def test_delete_document(store) -> None:
    _add(store)
    store.delete_document("doc-a", "test:sig")
    assert store.count("test:sig") == 1
    hits = store.search("test:sig", [1.0, 0.0, 0.0], top_k=5)
    assert [hit.id for hit in hits] == ["c"]


def test_delete_document_across_signatures(store) -> None:
    _add(store, "test:one")
    _add(store, "test:two")
    store.delete_document("doc-a")
    assert store.count("test:one") == 1
    assert store.count("test:two") == 1


def test_search_empty_collection(store) -> None:
    assert store.count("empty:sig") == 0
    assert store.search("empty:sig", [1.0, 0.0, 0.0], top_k=5) == []


def test_separate_signatures_are_isolated(store) -> None:
    _add(store, "test:one")
    assert store.count("test:one") == 3
    assert store.count("test:two") == 0
    assert store.collection_name("test:one") != store.collection_name("test:two")
