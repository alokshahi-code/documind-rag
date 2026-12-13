"""Upload validation and secure file persistence utilities."""

from __future__ import annotations

import hashlib
import re
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fastapi import UploadFile

from app.core.exceptions import (
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    ValidationError,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({".pdf", ".txt", ".docx", ".csv"})
SUPPORTED_CONTENT_TYPES: Final[dict[str, frozenset[str]]] = {
    ".pdf": frozenset(
        {"application/pdf", "application/x-pdf", "application/octet-stream", ""}
    ),
    ".txt": frozenset(
        {"text/plain", "text/csv", "application/octet-stream", "text/*", ""}
    ),
    ".csv": frozenset(
        {
            "text/csv",
            "application/csv",
            "text/plain",
            "application/octet-stream",
            "text/*",
            "",
        }
    ),
    ".docx": frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
            "application/x-zip-compressed",
            "application/octet-stream",
            "",
        }
    ),
}
DEFAULT_CONTENT_TYPES: Final[dict[str, str]] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
READ_CHUNK_SIZE: Final[int] = 1024 * 1024
CONTROL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass(frozen=True)
class SavedUpload:
    """Result of streaming an upload to disk."""

    path: Path
    filename: str
    file_type: str
    mime_type: str
    size_bytes: int
    sha256: str


def sanitize_filename(raw_name: str | None, fallback_extension: str = ".bin") -> str:
    """Return a safe display filename with no path components.

    The original filename is only retained as metadata; files on disk always use
    a generated UUID, which removes any opportunity for path traversal.
    """
    if not raw_name:
        return f"document{fallback_extension}"
    # Handle both POSIX and Windows separators regardless of host platform.
    candidate = raw_name.replace("\\", "/").split("/")[-1]
    candidate = candidate.replace("\x00", "").strip().strip(".")
    candidate = CONTROL_CHAR_RE.sub("", candidate)
    candidate = re.sub(r"\s+", " ", candidate)
    if candidate in {"", ".", ".."}:
        return f"document{fallback_extension}"
    if len(candidate) > 200:
        suffix = Path(candidate).suffix[:10]
        candidate = candidate[: 200 - len(suffix)] + suffix
    return candidate


def get_extension(filename: str) -> str:
    """Extract and normalise the file extension."""
    return Path(filename).suffix.lower()


def validate_upload_metadata(
    filename: str | None,
    content_type: str | None,
    size_bytes: int | None,
    *,
    max_size_bytes: int,
) -> tuple[str, str, str]:
    """Validate extension, MIME type and declared size.

    Returns ``(safe_filename, extension, normalised_mime_type)``.
    """
    extension = get_extension(filename or "")
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or 'unknown'}'. "
            "Upload PDF, DOCX, TXT, or CSV files."
        )

    safe_name = sanitize_filename(filename, extension)
    if get_extension(safe_name) != extension:
        # Defensive: sanitisation must never change the validated extension.
        safe_name = f"{Path(safe_name).stem}{extension}"

    mime = (content_type or "").split(";")[0].strip().lower()
    allowed = SUPPORTED_CONTENT_TYPES[extension]
    if mime and mime not in allowed:
        # Browsers occasionally send text/* for TXT and CSV; allow text/* there.
        if not (extension in {".txt", ".csv"} and mime.startswith("text/")):
            raise UnsupportedFileTypeError(
                f"Content type '{mime}' does not match the '{extension}' extension."
            )
    if extension == ".pdf" and mime.startswith("text/"):
        raise UnsupportedFileTypeError("A text content type cannot be used for a PDF upload.")
    if extension == ".docx" and mime.startswith("text/"):
        raise UnsupportedFileTypeError("A text content type cannot be used for a DOCX upload.")
    if extension in {".txt", ".csv"} and mime == "application/pdf":
        raise UnsupportedFileTypeError(
            f"A PDF content type cannot be used for a {extension.upper()} upload."
        )

    if size_bytes is not None and size_bytes > max_size_bytes:
        raise FileTooLargeError(
            f"File exceeds the maximum size of {max_size_bytes // (1024 * 1024)} MB."
        )
    if size_bytes is not None and size_bytes == 0:
        raise EmptyDocumentError("The uploaded file is empty.")

    return safe_name, extension, mime or DEFAULT_CONTENT_TYPES[extension]


def _looks_like_pdf(header: bytes) -> bool:
    return b"%PDF-" in header[:1024]


def _looks_like_docx(path: Path) -> bool:
    """A DOCX file is an OOXML zip archive containing word/document.xml."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except (zipfile.BadZipFile, OSError):
        return False
    return "word/document.xml" in names


def _looks_like_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    if not data:
        return False
    control_count = len(CONTROL_CHAR_RE.findall(data.decode("latin-1", errors="ignore")))
    return (control_count / max(len(data), 1)) < 0.02


async def save_upload(
    upload: UploadFile,
    destination_dir: Path,
    *,
    max_bytes: int,
    document_id: str | None = None,
) -> SavedUpload:
    """Stream an upload to disk while enforcing the size limit.

    The file is hashed as it is written. Invalid or oversized files are removed
    before an exception is raised.
    """
    document_id = document_id or str(uuid.uuid4())
    extension = get_extension(upload.filename or "")
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError("Only PDF, DOCX, TXT, and CSV files are supported.")

    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{document_id}{extension}"
    temporary = destination.with_suffix(destination.suffix + ".part")

    digest = hashlib.sha256()
    total = 0
    try:
        with temporary.open("wb") as output:
            while True:
                chunk = await upload.read(READ_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the maximum size of {max_bytes // (1024 * 1024)} MB."
                    )
                digest.update(chunk)
                output.write(chunk)
            output.flush()

        if total == 0:
            raise EmptyDocumentError("The uploaded file is empty.")

        with temporary.open("rb") as handle:
            header = handle.read(4096)

        if extension == ".pdf" and not _looks_like_pdf(header):
            raise UnsupportedFileTypeError(
                "The uploaded file is not a valid PDF (missing PDF signature)."
            )
        if extension in {".txt", ".csv"} and not _looks_like_text(header):
            raise UnsupportedFileTypeError(
                f"The uploaded {extension[1:].upper()} file appears to be binary, not text."
            )
        if extension == ".docx" and not _looks_like_docx(temporary):
            raise UnsupportedFileTypeError(
                "The uploaded file is not a valid DOCX document."
            )

        temporary.replace(destination)
        return SavedUpload(
            path=destination,
            filename=sanitize_filename(upload.filename, extension),
            file_type=extension.lstrip("."),
            mime_type=(upload.content_type or "").split(";")[0]
            or DEFAULT_CONTENT_TYPES[extension],
            size_bytes=total,
            sha256=digest.hexdigest(),
        )
    except Exception:
        temporary.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def safe_unlink(path: Path, allowed_root: Path) -> bool:
    """Delete *path* only when it resolves inside *allowed_root*.

    Returns ``True`` when a file was removed. This guards against a corrupted or
    malicious database row pointing outside the upload directory.
    """
    try:
        resolved = path.resolve()
        root = allowed_root.resolve()
        if not resolved.is_relative_to(root):
            logger.warning("Refusing to delete file outside upload root", extra={"path": str(path)})
            return False
        if resolved.is_file():
            resolved.unlink()
            return True
    except OSError:
        logger.exception("Failed to delete upload", extra={"path": str(path)})
    return False
