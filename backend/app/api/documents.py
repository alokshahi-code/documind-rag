"""Document upload, listing, inspection, and deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.api.deps import get_document_service
from app.schemas.document import (
    DocumentHighlight,
    DocumentPageResponse,
    DocumentPreviewResponse,
    DocumentResponse,
    UploadItemResult,
    UploadResponse,
)
from app.services.document_service import DocumentService, IngestOutcome

router = APIRouter(tags=["documents"])


def _item(outcome: IngestOutcome, service: DocumentService) -> UploadItemResult:
    document = (
        service.document_to_response(outcome.document) if outcome.document is not None else None
    )
    return UploadItemResult(
        filename=outcome.filename,
        status=outcome.status,  # type: ignore[arg-type]
        message=outcome.message,
        document=document,
        existing_document_id=outcome.existing_document_id,
    )


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index PDF/TXT documents",
    responses={
        207: {"description": "Partial success (some files failed or were duplicates)"},
        409: {"description": "All files were duplicates"},
        422: {"description": "All files failed validation/processing"},
    },
)
async def upload_documents(
    response: Response,
    files: list[UploadFile] = File(..., description="One or more PDF/TXT files"),
    service: DocumentService = Depends(get_document_service),
) -> UploadResponse:
    """Validate, extract, chunk, embed, and index one or more documents."""
    outcomes = await service.ingest_uploads(files)
    items = [_item(outcome, service) for outcome in outcomes]
    succeeded = sum(1 for item in items if item.status == "created")
    duplicates = sum(1 for item in items if item.status == "duplicate")
    failed = sum(1 for item in items if item.status == "failed")

    if succeeded and (duplicates or failed):
        response.status_code = 207
    elif not succeeded and duplicates and not failed:
        response.status_code = status.HTTP_409_CONFLICT
    elif not succeeded:
        response.status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    return UploadResponse(
        results=items,
        total=len(items),
        succeeded=succeeded,
        duplicates=duplicates,
        failed=failed,
    )


@router.get(
    "/documents",
    response_model=list[DocumentResponse],
    summary="List uploaded documents",
)
def list_documents(service: DocumentService = Depends(get_document_service)) -> list[DocumentResponse]:
    """Return all documents, newest first."""
    return service.list_documents()


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    summary="Get document metadata",
)
def get_document(
    document_id: str, service: DocumentService = Depends(get_document_service)
) -> DocumentResponse:
    """Return one document's metadata and processing status."""
    return service.get_document(document_id)


@router.get(
    "/documents/{document_id}/preview",
    response_model=DocumentPreviewResponse,
    summary="Preview extracted document pages",
)
def preview_document(
    document_id: str,
    page: int | None = Query(default=None, ge=1, description="Single page number to preview"),
    max_pages: int = Query(default=5, ge=1, le=20),
    max_chars: int = Query(default=5000, ge=500, le=50000),
    highlight: str | None = Query(
        default=None,
        max_length=500,
        description="Optional text to locate and highlight inside the returned pages",
    ),
    service: DocumentService = Depends(get_document_service),
) -> DocumentPreviewResponse:
    """Return bounded page text from the stored upload with optional highlights."""
    document, pages, highlights, truncated = service.preview(
        document_id,
        page=page,
        max_pages=max_pages,
        max_chars=max_chars,
        highlight=highlight,
    )
    return DocumentPreviewResponse(
        document_id=document.id,
        filename=document.original_filename,
        file_type=document.file_type,
        page_count=document.page_count,
        pages=[DocumentPageResponse(page_number=item.page_number, text=item.text) for item in pages],
        highlights=[DocumentHighlight(**item) for item in highlights],
        highlight=(highlight or None),
        truncated=truncated,
    )


@router.get(
    "/documents/{document_id}/download",
    summary="Download the original uploaded document",
    response_class=FileResponse,
)
def download_document(
    document_id: str, service: DocumentService = Depends(get_document_service)
) -> FileResponse:
    """Stream the original stored file, restricted to the upload directory."""
    path, document = service.resolve_download(document_id)
    return FileResponse(
        path,
        media_type=document.mime_type,
        filename=document.original_filename,
        headers={"Cache-Control": "private, no-store"},
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
def delete_document(
    document_id: str, service: DocumentService = Depends(get_document_service)
) -> Response:
    """Delete document metadata, vectors, and the stored upload."""
    service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
