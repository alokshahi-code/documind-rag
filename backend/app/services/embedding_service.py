"""Embedding orchestration: batching, validation, and query embedding."""

from __future__ import annotations

from collections.abc import Sequence

from app.core.exceptions import EmbeddingError, ValidationError
from app.llm.base import EmbeddingProvider
from app.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Batch requests to an embedding provider and validate vector integrity."""

    def __init__(self, provider: EmbeddingProvider, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.provider = provider
        self.batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunks in batches, preserving input order."""
        cleaned = [text.strip() for text in texts]
        if not cleaned:
            return []
        if any(not text for text in cleaned):
            raise ValidationError("Cannot embed empty text chunks.")

        vectors: list[list[float]] = []
        total_batches = (len(cleaned) + self.batch_size - 1) // self.batch_size
        for batch_number in range(total_batches):
            start = batch_number * self.batch_size
            batch = cleaned[start : start + self.batch_size]
            logger.info(
                "Embedding batch",
                extra={
                    "provider": self.provider.name,
                    "model": self.provider.model,
                    "batch": batch_number + 1,
                    "total_batches": total_batches,
                    "batch_size": len(batch),
                },
            )
            batch_vectors = self.provider.embed_documents(batch)
            self._validate(batch_vectors, expected=len(batch))
            vectors.extend(batch_vectors)

        self._validate(vectors, expected=len(cleaned))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query with the same model used for ingestion."""
        text = query.strip()
        if not text:
            raise ValidationError("Query must not be empty.")
        vector = self.provider.embed_query(text)
        self._validate([vector], expected=1)
        return vector

    @staticmethod
    def _validate(vectors: list[list[float]], *, expected: int) -> None:
        if len(vectors) != expected:
            raise EmbeddingError("Embedding provider returned an unexpected number of vectors.")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise EmbeddingError("Embedding provider returned inconsistent vector dimensions.")
        if 0 in dimensions:
            raise EmbeddingError("Embedding provider returned an empty vector.")
        for vector in vectors:
            if not all(isinstance(value, (int, float)) for value in vector):
                raise EmbeddingError("Embedding provider returned non-numeric values.")
