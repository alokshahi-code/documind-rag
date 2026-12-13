"""Document ingestion and lifecycle service."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import anyio
from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.config import Settings
from app.core.exceptions import (
    AppError,
    DocumentNotFoundError,
    DocumentProcessingError,
    EmptyDocumentError,
    ProviderConfigurationError,
    ValidationError,
)
from app.database.database import Database
from app.database.models import Document
from app.schemas.document import DocumentResponse
from app.services.chunking_service import ChunkingService
from app.services.document_processor import PageText, extract_document
from app.services.embedding_service import EmbeddingService
from app.services.page_text_service import PageTextService
from app.services.vector_store import ChromaVectorStore
from app.utils.file_validation import (
    SavedUpload,
    save_upload,
    safe_unlink,
    validate_upload_metadata,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class IngestOutcome:
    """Per-file ingestion result used by the API layer."""

    filename: str
    status: str  # created | duplicate | failed
    message: str
    document: Document | None = None
    existing_document_id: str | None = None


class DocumentService:
    """Coordinates validation, extraction, chunking, embedding, and storage."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        vector_store: ChromaVectorStore,
        chunker: ChunkingService,
        embedding_service_getter: Callable[[], EmbeddingService],
        page_text: PageTextService | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.vector_store = vector_store
        self.chunker = chunker
        self._get_embedding_service = embedding_service_getter
        self.page_text = page_text or PageTextService(database, settings)

    # --------------------------------------------------------------- helpers
    def ensure_embedding_ready(self) -> None:
        """Fail fast with a 503 when the embedding provider is unconfigured."""
        self._get_embedding_service()

    def _to_response(self, document: Document) -> DocumentResponse:
        response = DocumentResponse.model_validate(document)
        return response.model_copy(
            update={
                "compatible_with_current_embedding": (
                    document.embedding_signature == self.settings.embedding_signature
                )
            }
        )

    def list_documents(self) -> list[DocumentResponse]:
        """Return all documents, newest first."""
        with self.database.session() as session:
            documents = session.scalars(
                select(Document).order_by(Document.created_at.desc())
            ).all()
            return [self._to_response(document) for document in documents]

    def get_document(self, document_id: str) -> DocumentResponse:
        """Return one document or raise a 404."""
        with self.database.session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
            return self._to_response(document)

    def _find_by_hash(self, sha256: str) -> Document | None:
        with self.database.session() as session:
            return session.scalar(select(Document).where(Document.sha256 == sha256))

    def _create_record(self, **values) -> Document:
        with self.database.session() as session:
            document = Document(**values)
            session.add(document)
            session.flush()
            session.refresh(document)
            return document

    def _update_record(self, document_id: str, **values) -> Document:
        with self.database.session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
            for key, value in values.items():
                setattr(document, key, value)
            session.flush()
            session.refresh(document)
            return document

    def _delete_failed_record(self, document: Document) -> None:
        """Allow retrying a file that previously failed ingestion."""
        try:
            self.vector_store.delete_document(document.id, document.embedding_signature)
        except AppError:
            logger.warning("Could not clean failed document vectors", extra={"document_id": document.id})
        safe_unlink(Path(document.file_path), self.settings.upload_directory)
        with self.database.session() as session:
            existing = session.get(Document, document.id)
            if existing is not None:
                session.delete(existing)

    # --------------------------------------------------------------- ingestion
    async def ingest_uploads(self, uploads: list[UploadFile]) -> list[IngestOutcome]:
        """Validate and ingest a batch of uploaded files.

        Each file is processed independently so one bad document does not abort
        a multi-file upload. Single-file validation failures are re-raised so the
        API can return precise 4xx status codes.
        """
        if not uploads:
            raise ValidationError("At least one PDF or TXT file is required.")
        if len(uploads) > self.settings.max_files_per_request:
            raise ValidationError(
                f"At most {self.settings.max_files_per_request} files can be uploaded at once."
            )
        self.ensure_embedding_ready()

        outcomes: list[IngestOutcome] = []
        hashes_in_request: dict[str, str] = {}

        for upload in uploads:
            try:
                outcome = await self._ingest_one(upload, hashes_in_request)
                outcomes.append(outcome)
            except AppError as exc:
                if len(uploads) == 1:
                    raise
                outcomes.append(
                    IngestOutcome(
                        filename=upload.filename or "unknown",
                        status="failed",
                        message=exc.message,
                    )
                )
                await upload.close()
            except Exception:
                logger.exception(
                    "Unexpected upload failure",
                    extra={"document_filename": upload.filename},
                )
                if len(uploads) == 1:
                    raise
                outcomes.append(
                    IngestOutcome(
                        filename=upload.filename or "unknown",
                        status="failed",
                        message="The document could not be processed.",
                    )
                )
                await upload.close()
        return outcomes

    async def _ingest_one(
        self, upload: UploadFile, hashes_in_request: dict[str, str]
    ) -> IngestOutcome:
        safe_name, extension, mime_type = validate_upload_metadata(
            upload.filename,
            upload.content_type,
            getattr(upload, "size", None),
            max_size_bytes=self.settings.max_file_size_bytes,
        )
        document_id = str(uuid.uuid4())
        saved = await save_upload(
            upload,
            self.settings.upload_directory,
            max_bytes=self.settings.max_file_size_bytes,
            document_id=document_id,
        )
        # Extraction, embedding, and Chroma writes are synchronous and can be
        # slow; run them in a worker thread so the event loop stays responsive.
        return await anyio.to_thread.run_sync(
            self._process_saved, saved, safe_name, mime_type, hashes_in_request
        )

    def _process_saved(
        self,
        saved: SavedUpload,
        safe_name: str,
        mime_type: str,
        hashes_in_request: dict[str, str],
    ) -> IngestOutcome:
        document_id = saved.path.stem
        # In-batch duplicate (same bytes uploaded twice in one request).
        if saved.sha256 in hashes_in_request:
            saved.path.unlink(missing_ok=True)
            return IngestOutcome(
                filename=safe_name,
                status="duplicate",
                message="This file duplicates another file in the same upload.",
                existing_document_id=hashes_in_request[saved.sha256],
            )
        hashes_in_request[saved.sha256] = document_id

        existing = self._find_by_hash(saved.sha256)
        if existing is not None and existing.status in {"ready", "processing"}:
            saved.path.unlink(missing_ok=True)
            return IngestOutcome(
                filename=safe_name,
                status="duplicate",
                message="This document has already been uploaded.",
                existing_document_id=existing.id,
            )
        if existing is not None and existing.status == "failed":
            # A failed ingestion is retryable; remove its metadata/vectors/file.
            self._delete_failed_record(existing)

        provider = self._get_embedding_service().provider
        try:
            record = self._create_record(
                id=document_id,
                original_filename=safe_name,
                file_path=str(saved.path),
                file_type=saved.file_type,
                mime_type=mime_type or saved.mime_type,
                size_bytes=saved.size_bytes,
                sha256=saved.sha256,
                status="processing",
                embedding_provider=provider.name,
                embedding_model=provider.model,
                embedding_signature=provider.signature,
            )
        except IntegrityError:
            saved.path.unlink(missing_ok=True)
            duplicate = self._find_by_hash(saved.sha256)
            if duplicate is not None:
                return IngestOutcome(
                    filename=safe_name,
                    status="duplicate",
                    message="This document has already been uploaded.",
                    existing_document_id=duplicate.id,
                )
            raise

        try:
            extraction = extract_document(saved.path, saved.file_type)
            chunks = self.chunker.chunk_document(
                document_id=document_id,
                filename=safe_name,
                file_type=saved.file_type,
                embedding_signature=provider.signature,
                pages=extraction.pages,
            )
            vectors = self._get_embedding_service().embed_documents(
                [chunk.text for chunk in chunks]
            )
            self.vector_store.add_chunks(
                provider.signature,
                ids=[chunk.id for chunk in chunks],
                texts=[chunk.text for chunk in chunks],
                metadatas=[chunk.metadata for chunk in chunks],
                embeddings=vectors,
            )
            record = self._update_record(
                document_id,
                status="ready",
                page_count=extraction.page_count,
                chunk_count=len(chunks),
                title=extraction.metadata.get("title") or Path(safe_name).stem,
                author=extraction.metadata.get("author"),
                error_message=None,
                processed_at=datetime.now(timezone.utc),
            )
            try:
                self.page_text.save_pages(document_id, extraction.pages)
            except Exception:
                # The cache is rebuilt lazily from the stored file on demand.
                logger.warning(
                    "Could not cache document pages", extra={"document_id": document_id}
                )
            logger.info(
                "Document ingested",
                extra={
                    "document_id": document_id,
                    "document_filename": safe_name,
                    "chunks": len(chunks),
                    "pages": extraction.page_count,
                    "extractor": extraction.extractor,
                },
            )
            return IngestOutcome(
                filename=safe_name,
                status="created",
                message=f"Indexed {len(chunks)} chunks from {extraction.page_count} page(s).",
                document=record,
            )
        except ProviderConfigurationError:
            self._fail_document(document_id, saved.path, "Embedding provider is not configured.")
            raise
        except EmptyDocumentError as exc:
            self._fail_document(document_id, saved.path, exc.message)
            return IngestOutcome(filename=safe_name, status="failed", message=exc.message)
        except AppError as exc:
            logger.warning(
                "Document ingestion failed",
                extra={"document_id": document_id, "error": exc.message},
            )
            self._fail_document(document_id, saved.path, exc.message)
            return IngestOutcome(filename=safe_name, status="failed", message=exc.message)
        except Exception:
            logger.exception("Unexpected ingestion error", extra={"document_id": document_id})
            self._fail_document(
                document_id, saved.path, "The document could not be processed."
            )
            return IngestOutcome(
                filename=safe_name,
                status="failed",
                message="The document could not be processed.",
            )

    def _fail_document(self, document_id: str, path: Path, message: str) -> None:
        """Mark a document failed and remove partial vectors/files."""
        try:
            self.vector_store.delete_document(
                document_id, self.settings.embedding_signature
            )
        except Exception:
            logger.warning(
                "Could not remove partial vectors", extra={"document_id": document_id}
            )
        safe_unlink(path, self.settings.upload_directory)
        try:
            self._update_record(
                document_id,
                status="failed",
                error_message=message[:2000],
                chunk_count=0,
                processed_at=datetime.now(timezone.utc),
            )
        except AppError:
            logger.exception("Could not mark document failed", extra={"document_id": document_id})

    # ------------------------------------------------------------------ deletion
    def delete_document(self, document_id: str) -> None:
        """Delete vectors, metadata, and the stored file."""
        with self.database.session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
            signature = document.embedding_signature
            file_path = Path(document.file_path)

        self.vector_store.delete_document(document_id, signature)
        safe_unlink(file_path, self.settings.upload_directory)
        with self.database.session() as session:
            entity = session.get(Document, document_id)
            if entity is not None:
                session.delete(entity)
        logger.info("Document deleted", extra={"document_id": document_id})

    def document_to_response(self, document: Document) -> DocumentResponse:
        """Convert an ORM document to its API representation."""
        return self._to_response(document)

    # ------------------------------------------------------ pages / preview / file
    def get_pages(self, document_id: str, *, refresh: bool = False) -> list[PageText]:
        """Return cleaned page text, using the cache when available."""
        return self.page_text.get_pages(document_id, refresh=refresh)

    def preview(
        self,
        document_id: str,
        *,
        page: int | None = None,
        max_pages: int = 5,
        max_chars: int = 5000,
        highlight: str | None = None,
    ) -> tuple[Document, list[PageText], list[dict[str, int]], bool]:
        """Return a bounded preview of the stored document text."""
        return self.page_text.preview(
            document_id,
            page=page,
            max_pages=max_pages,
            max_chars=max_chars,
            highlight=highlight,
        )

    def resolve_download(self, document_id: str) -> tuple[Path, Document]:
        """Return a stored file only when it remains inside the upload directory."""
        with self.database.session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
            path = Path(document.file_path).resolve()
            upload_root = self.settings.upload_directory.resolve()
            if not path.is_relative_to(upload_root):
                logger.warning(
                    "Blocked download outside the upload directory",
                    extra={"document_id": document_id},
                )
                raise DocumentProcessingError("The stored document is not accessible.")
            if not path.is_file():
                raise DocumentProcessingError("The stored document file is missing.")
            return path, document

    def status_counts(self) -> dict[str, int]:
        """Return counts of documents by status (used by health checks)."""
        with self.database.session() as session:
            rows = session.execute(
                select(Document.status, func.count(Document.id)).group_by(Document.status)
            ).all()
            return {str(status): int(count) for status, count in rows}
