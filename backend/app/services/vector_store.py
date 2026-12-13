"""ChromaDB vector store adapter.

Each embedding ``signature`` (provider + model + optional dimensions) receives a
separate collection. This makes provider switching safe: vectors produced by
different models never share a collection or trigger dimension mismatches.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.exceptions import VectorStoreError
from app.utils.logger import get_logger

logger = get_logger(__name__)

ADD_BATCH_SIZE = 400
COLLECTION_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass
class RetrievedChunk:
    """A vector-search hit with score and metadata."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0

    @property
    def document_id(self) -> str:
        return str(self.metadata.get("document_id", ""))

    @property
    def filename(self) -> str:
        return str(self.metadata.get("filename", "Unknown document"))

    @property
    def page_start(self) -> int | None:
        value = self.metadata.get("page_start")
        return int(value) if isinstance(value, (int, float)) else None

    @property
    def page_end(self) -> int | None:
        value = self.metadata.get("page_end")
        return int(value) if isinstance(value, (int, float)) else None


class ChromaVectorStore:
    """Persistent ChromaDB-backed vector store."""

    def __init__(
        self,
        persist_directory: Path | str,
        *,
        collection_prefix: str = "document_chunks",
        client: chromadb.ClientAPI | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_prefix = collection_prefix
        try:
            if client is not None:
                self._client = client
            else:
                self.persist_directory.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_directory),
                    settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
                )
        except Exception as exc:
            logger.exception("Failed to initialise ChromaDB")
            raise VectorStoreError(
                "The vector database could not be initialised. Check the storage directory permissions."
            ) from exc

    # ------------------------------------------------------------------ helpers
    def collection_name(self, signature: str) -> str:
        digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
        raw = f"{self.collection_prefix}_{digest}"
        cleaned = COLLECTION_NAME_RE.sub("_", raw).strip("._-")
        if len(cleaned) < 3:
            cleaned = f"chunks_{digest}"
        return cleaned[:63]

    def _collection(self, signature: str):
        try:
            return self._client.get_or_create_collection(
                name=self.collection_name(signature),
                metadata={"hnsw:space": "cosine", "embedding_signature": signature},
            )
        except Exception as exc:
            logger.exception("Failed to open Chroma collection", extra={"signature": signature})
            raise VectorStoreError("The vector collection could not be opened.") from exc

    @staticmethod
    def _where(
        document_ids: list[str] | None,
        file_types: list[str] | None,
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if document_ids:
            clauses.append({"document_id": {"$in": document_ids}})
        if file_types:
            clauses.append({"file_type": {"$in": file_types}})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    # ------------------------------------------------------------------ writes
    def add_chunks(
        self,
        signature: str,
        *,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert chunks in bounded batches (idempotent by deterministic IDs)."""
        if not ids:
            return
        if not (len(ids) == len(texts) == len(metadatas) == len(embeddings)):
            raise ValueError("Chunk ids, texts, metadata and embeddings must have equal length")
        collection = self._collection(signature)
        try:
            for start in range(0, len(ids), ADD_BATCH_SIZE):
                end = start + ADD_BATCH_SIZE
                collection.upsert(
                    ids=ids[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                    embeddings=embeddings[start:end],
                )
        except Exception as exc:
            logger.exception(
                "Failed to insert chunks",
                extra={"signature": signature, "chunk_count": len(ids)},
            )
            raise VectorStoreError("Document chunks could not be stored in the vector database.") from exc
        logger.info(
            "Stored chunks",
            extra={"signature": signature, "chunk_count": len(ids)},
        )

    def delete_document(self, document_id: str, signature: str | None = None) -> None:
        """Delete all vector records for a document.

        When *signature* is omitted, every collection is swept, which protects
        against metadata inconsistency.
        """
        try:
            if signature is not None:
                collections = [self._collection(signature)]
            else:
                collections = [
                    self._client.get_collection(name=collection.name)
                    for collection in self._client.list_collections()
                ]
            for collection in collections:
                collection.delete(where={"document_id": document_id})
        except Exception as exc:
            logger.exception("Failed to delete document vectors", extra={"document_id": document_id})
            raise VectorStoreError("The document vectors could not be deleted.") from exc

    # ------------------------------------------------------------------- reads
    def search(
        self,
        signature: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        similarity_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return the most similar chunks, optionally filtered and thresholded."""
        if not query_embedding:
            return []
        collection = self._collection(signature)
        try:
            total = collection.count()
            if total == 0:
                return []
            # Over-fetch to survive threshold filtering, then return at most top_k.
            candidate_count = min(max(top_k * 4, top_k), total)
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=candidate_count,
                where=self._where(document_ids, file_types),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception("Vector search failed", extra={"signature": signature})
            raise VectorStoreError("Semantic search failed. Please try again.") from exc

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]

        hits: list[RetrievedChunk] = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            if text is None:
                continue
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            if similarity_threshold is not None and score < similarity_threshold:
                continue
            hits.append(
                RetrievedChunk(
                    id=str(chunk_id),
                    text=str(text),
                    score=round(score, 6),
                    metadata=dict(metadata or {}),
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        hits = hits[:top_k]
        for rank, hit in enumerate(hits, start=1):
            hit.rank = rank
        return hits

    def count(self, signature: str) -> int:
        """Return the number of chunks in the signature's collection."""
        try:
            return self._collection(signature).count()
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Failed to count vectors")
            raise VectorStoreError("The vector store could not be queried.") from exc

    def ping(self) -> bool:
        """Check that the Chroma client is usable."""
        try:
            self._client.heartbeat()
            return True
        except Exception:  # pragma: no cover - runtime failure path
            logger.exception("ChromaDB health check failed")
            return False
