"""Embedding orchestration tests."""

from __future__ import annotations

import pytest

from app.core.exceptions import EmbeddingError, ValidationError
from app.services.embedding_service import EmbeddingService


def test_embed_documents_batches_and_preserves_order(fake_embedding) -> None:
    service = EmbeddingService(fake_embedding, batch_size=2)
    texts = [f"chunk number {index}" for index in range(5)]
    vectors = service.embed_documents(texts)
    assert len(vectors) == 5
    assert fake_embedding.document_batches == [2, 2, 1]
    assert all(len(vector) == 128 for vector in vectors)
    # Same text produces the same normalized vector.
    assert vectors[0] == pytest.approx(service.embed_documents([texts[0]])[0])


def test_embed_query_and_empty_inputs(fake_embedding) -> None:
    service = EmbeddingService(fake_embedding, batch_size=4)
    vector = service.embed_query("refund window")
    assert len(vector) == 128
    assert service.embed_documents([]) == []
    with pytest.raises(ValidationError):
        service.embed_query("   ")
    with pytest.raises(ValidationError):
        service.embed_documents(["valid", "  "])


def test_wrong_embedding_count_is_rejected(fake_embedding, monkeypatch) -> None:
    service = EmbeddingService(fake_embedding, batch_size=4)

    def broken(texts):
        return [[0.1, 0.2]] * (len(texts) - 1)

    monkeypatch.setattr(fake_embedding, "embed_documents", broken)
    with pytest.raises(EmbeddingError):
        service.embed_documents(["one", "two"])


def test_inconsistent_dimensions_are_rejected(fake_embedding, monkeypatch) -> None:
    service = EmbeddingService(fake_embedding, batch_size=4)
    monkeypatch.setattr(fake_embedding, "embed_documents", lambda texts: [[0.1], [0.1, 0.2]])
    with pytest.raises(EmbeddingError):
        service.embed_documents(["one", "two"])
