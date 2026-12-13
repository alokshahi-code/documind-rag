"""Text extraction and normalisation for PDF, DOCX, TXT, and CSV documents."""

from __future__ import annotations

import csv
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from app.core.exceptions import (
    DocumentProcessingError,
    EmptyDocumentError,
    PasswordProtectedPDFError,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_TRAILING_SPACES = re.compile(r"[ \t]+$", re.MULTILINE)
_MULTI_SPACES = re.compile(r"[ \t]{3,}")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class PageText:
    """Extracted, cleaned text for a single document page."""

    page_number: int
    text: str


@dataclass
class ExtractionResult:
    """Normalised extraction output plus document-level metadata."""

    pages: list[PageText]
    page_count: int
    extractor: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def total_characters(self) -> int:
        return sum(len(page.text) for page in self.pages)

    @property
    def has_text(self) -> bool:
        return any(page.text.strip() for page in self.pages)


def clean_text(text: str) -> str:
    """Normalise extracted text while preserving paragraph structure.

    * Unicode NFKC normalisation and zero-width removal.
    * Form feeds become paragraph breaks; other control characters are removed.
    * Trailing whitespace is stripped, runs of spaces are collapsed, and at most
      one blank line is retained between paragraphs.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL_CHARS.sub("", text)
    text = text.replace("\t", " ")
    text = _TRAILING_SPACES.sub("", text)
    text = _MULTI_SPACES.sub("  ", text)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _decode_text_bytes(data: bytes) -> str:
    """Decode TXT content using BOM-aware, progressively lenient encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = data.decode(encoding)
            if "\x00" in decoded:
                continue
            return decoded
        except (UnicodeDecodeError, LookupError):
            continue
    raise DocumentProcessingError("The text file encoding could not be detected.")


def extract_txt(path: Path) -> ExtractionResult:
    """Extract plain text from a TXT file."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DocumentProcessingError("The text file could not be read.") from exc
    if not data:
        raise EmptyDocumentError("The uploaded text file is empty.")
    text = clean_text(_decode_text_bytes(data))
    if not text:
        raise EmptyDocumentError("No meaningful text was found in the text file.")
    return ExtractionResult(
        pages=[PageText(page_number=1, text=text)],
        page_count=1,
        extractor="txt",
        metadata={"title": path.stem},
    )


def extract_csv(path: Path) -> ExtractionResult:
    """Flatten CSV rows into readable text, one line per record."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DocumentProcessingError("The CSV file could not be read.") from exc
    if not data:
        raise EmptyDocumentError("The uploaded CSV file is empty.")
    raw = _decode_text_bytes(data)
    try:
        rows = list(csv.reader(io.StringIO(raw)))
    except csv.Error as exc:
        raise DocumentProcessingError("The CSV file is malformed.") from exc

    lines: list[str] = []
    for row in rows:
        cells = [cell.strip() for cell in row if cell.strip()]
        if cells:
            lines.append(" | ".join(cells))
    text = clean_text("\n".join(lines))
    if not text:
        raise EmptyDocumentError("No meaningful text was found in the CSV file.")
    return ExtractionResult(
        pages=[PageText(page_number=1, text=text)],
        page_count=1,
        extractor="csv",
        metadata={"title": path.stem, "rows": str(len(lines))},
    )


_DOCX_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_docx(path: Path) -> ExtractionResult:
    """Extract paragraph text from a DOCX package without third-party libraries."""
    try:
        with zipfile.ZipFile(path) as archive:
            payload = archive.read("word/document.xml")
    except KeyError as exc:
        raise DocumentProcessingError(
            "The DOCX file does not contain a readable document body."
        ) from exc
    except (zipfile.BadZipFile, OSError) as exc:
        raise DocumentProcessingError("The DOCX file could not be opened.") from exc

    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise DocumentProcessingError("The DOCX document is corrupted.") from exc

    paragraphs: list[str] = []
    for paragraph in root.iter(f"{_DOCX_NAMESPACE}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{_DOCX_NAMESPACE}t"))
        cleaned = clean_text(text)
        if cleaned:
            paragraphs.append(cleaned)
    body = clean_text("\n\n".join(paragraphs))
    if not body:
        raise EmptyDocumentError("No readable text was found in the DOCX file.")
    return ExtractionResult(
        pages=[PageText(page_number=1, text=body)],
        page_count=1,
        extractor="docx",
        metadata={"title": path.stem, "paragraphs": str(len(paragraphs))},
    )


def _extract_pdf_pymupdf(path: Path) -> ExtractionResult:
    import pymupdf  # Imported lazily so TXT-only deployments still start.

    try:
        document = pymupdf.open(str(path))
    except Exception as exc:
        raise DocumentProcessingError("The PDF could not be opened.") from exc

    try:
        if document.needs_pass:
            raise PasswordProtectedPDFError(
                "This PDF is password-protected. Remove the password and upload it again."
            )
        pages: list[PageText] = []
        for index, page in enumerate(document):
            try:
                raw = page.get_text("text")
            except Exception:
                logger.warning("Failed to extract PDF page; continuing", extra={"page": index + 1})
                raw = ""
            pages.append(PageText(page_number=index + 1, text=clean_text(raw)))
        metadata = {
            key: str(value).strip()
            for key, value in (document.metadata or {}).items()
            if key in {"title", "author", "subject"} and value
        }
        return ExtractionResult(
            pages=pages,
            page_count=document.page_count,
            extractor="pymupdf",
            metadata=metadata,
        )
    finally:
        document.close()


def _extract_pdf_pypdf(path: Path) -> ExtractionResult:
    from pypdf import PdfReader
    from pypdf.errors import FileNotDecryptedError, PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            # Empty-password PDFs can still be read after an empty decrypt call.
            try:
                if reader.decrypt("") == 0:
                    raise PasswordProtectedPDFError(
                        "This PDF is password-protected. Remove the password and upload it again."
                    )
            except FileNotDecryptedError as exc:
                raise PasswordProtectedPDFError(
                    "This PDF is password-protected. Remove the password and upload it again."
                ) from exc
        pages: list[PageText] = []
        for index, page in enumerate(reader.pages):
            try:
                raw = page.extract_text() or ""
            except Exception:
                logger.warning("Failed to extract PDF page; continuing", extra={"page": index + 1})
                raw = ""
            pages.append(PageText(page_number=index + 1, text=clean_text(raw)))
        meta = reader.metadata or {}
        metadata = {
            key: str(meta.get(source)).strip()
            for key, source in (("title", "/Title"), ("author", "/Author"), ("subject", "/Subject"))
            if meta.get(source)
        }
        return ExtractionResult(
            pages=pages,
            page_count=len(reader.pages),
            extractor="pypdf",
            metadata=metadata,
        )
    except PasswordProtectedPDFError:
        raise
    except (PdfReadError, ValueError, OSError) as exc:
        raise DocumentProcessingError("The PDF is corrupted or unreadable.") from exc


def extract_pdf(path: Path) -> ExtractionResult:
    """Extract page-level PDF text with PyMuPDF, falling back to PyPDF."""
    errors: list[str] = []
    for extractor in (_extract_pdf_pymupdf, _extract_pdf_pypdf):
        try:
            result = extractor(path)
            if result.has_text:
                return result
            # Keep the result: it may be a scanned/image-only PDF.
            if len(result.pages) > 0:
                raise EmptyDocumentError(
                    "No extractable text was found. The PDF may be scanned; "
                    "OCR is not enabled in this deployment."
                )
        except PasswordProtectedPDFError:
            raise
        except EmptyDocumentError:
            raise
        except Exception as exc:
            errors.append(f"{extractor.__name__}: {exc}")
            logger.warning(
                "PDF extractor failed", extra={"extractor": extractor.__name__, "error": str(exc)}
            )

    raise DocumentProcessingError(
        "The PDF could not be processed. It may be corrupted. "
        "Details were written to the server log."
    )


def extract_document(path: Path, file_type: str) -> ExtractionResult:
    """Dispatch extraction based on validated file type."""
    if file_type == "pdf":
        result = extract_pdf(path)
    elif file_type == "txt":
        result = extract_txt(path)
    elif file_type == "csv":
        result = extract_csv(path)
    elif file_type == "docx":
        result = extract_docx(path)
    else:  # pragma: no cover - guarded by upload validation
        raise DocumentProcessingError(f"Unsupported file type: {file_type}")

    if not result.has_text:
        raise EmptyDocumentError("No extractable text was found in the document.")
    return result
