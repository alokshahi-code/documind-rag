"""Application error hierarchy.

Services raise these typed errors; FastAPI exception handlers convert them to
consistent JSON responses. Internal details (stack traces, provider payloads)
are logged but never returned to clients.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for expected, client-safe application errors."""

    status_code: int = 500
    code: str = "internal_error"
    default_message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: Any = None,
    ) -> None:
        self.message = message or self.default_message
        self.details = details
        super().__init__(self.message)


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"
    default_message = "The request could not be validated."


class UnsupportedFileTypeError(AppError):
    status_code = 415
    code = "unsupported_file_type"
    default_message = "Only PDF and TXT files are supported."


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"
    default_message = "The uploaded file exceeds the maximum allowed size."


class DocumentProcessingError(AppError):
    status_code = 422
    code = "document_processing_error"
    default_message = "The document could not be processed."


class EmptyDocumentError(DocumentProcessingError):
    status_code = 422
    code = "empty_document"
    default_message = "No extractable text was found in the document."


class PasswordProtectedPDFError(DocumentProcessingError):
    status_code = 422
    code = "password_protected_pdf"
    default_message = "Password-protected PDFs are not supported."


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"
    default_message = "The requested document was not found."


class DuplicateDocumentError(AppError):
    status_code = 409
    code = "duplicate_document"
    default_message = "This document has already been uploaded."


class ChatSessionNotFoundError(AppError):
    status_code = 404
    code = "chat_session_not_found"
    default_message = "The requested chat session was not found."


class DatasetNotFoundError(AppError):
    status_code = 404
    code = "evaluation_dataset_not_found"
    default_message = "The requested evaluation dataset was not found."


class EvaluationRunNotFoundError(AppError):
    status_code = 404
    code = "evaluation_run_not_found"
    default_message = "The requested evaluation run was not found."


class SummarizationError(AppError):
    status_code = 422
    code = "summarization_failed"
    default_message = "The document summary could not be generated."


class ComparisonError(AppError):
    status_code = 422
    code = "comparison_failed"
    default_message = "The documents could not be compared."


class ProviderConfigurationError(AppError):
    status_code = 503
    code = "provider_not_configured"
    default_message = (
        "The selected AI provider is not configured. Add its API key to the .env file."
    )


class ProviderRequestError(AppError):
    status_code = 502
    code = "provider_request_failed"
    default_message = "The AI provider request failed. Please try again."


class EmbeddingError(ProviderRequestError):
    code = "embedding_failed"
    default_message = "The document could not be embedded. Please try again."


class VectorStoreError(AppError):
    status_code = 503
    code = "vector_store_error"
    default_message = "The vector store is currently unavailable."


class RateLimitExceededError(AppError):
    status_code = 429
    code = "rate_limit_exceeded"
    default_message = "Too many requests. Please slow down and try again."


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"
    default_message = "The service is temporarily unavailable."
