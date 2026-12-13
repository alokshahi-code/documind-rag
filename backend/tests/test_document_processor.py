"""Text extraction and cleaning tests."""

from __future__ import annotations

import pytest

from app.core.exceptions import (
    DocumentProcessingError,
    EmptyDocumentError,
    PasswordProtectedPDFError,
)
from app.services.document_processor import (
    clean_text,
    extract_csv,
    extract_document,
    extract_docx,
    extract_pdf,
    extract_txt,
)
from tests.conftest import create_pdf, docx_bytes


def test_clean_text_preserves_paragraphs_and_removes_control_chars() -> None:
    raw = "Line one  \r\n\r\n\r\n\x00\x07Line two\t\twith spaces\fLast page"
    cleaned = clean_text(raw)
    assert cleaned == "Line one\n\nLine two  with spaces\nLast page"
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_txt_handles_utf8_and_cp1252(tmp_path) -> None:
    utf8 = tmp_path / "utf8.txt"
    utf8.write_text("Café policy\n\nRefunds take 5 days.", encoding="utf-8")
    result = extract_txt(utf8)
    assert result.page_count == 1
    assert result.pages[0].page_number == 1
    assert "Café policy" in result.pages[0].text

    cp1252 = tmp_path / "cp1252.txt"
    cp1252.write_bytes("Café".encode("cp1252"))
    result = extract_txt(cp1252)
    assert "Café" in result.pages[0].text


def test_extract_txt_rejects_empty_file(tmp_path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    with pytest.raises(EmptyDocumentError):
        extract_txt(empty)


def test_extract_pdf_with_page_numbers(tmp_path) -> None:
    path = tmp_path / "policy.pdf"
    create_pdf(
        path,
        [
            "REFUND POLICY. Customers may request a refund within 30 days.",
            "SHIPPING POLICY. Standard shipping takes 3 to 5 business days.",
        ],
    )
    result = extract_pdf(path)
    assert result.page_count == 2
    assert result.extractor in {"pymupdf", "pypdf"}
    assert result.pages[0].page_number == 1
    assert "refund" in result.pages[0].text.lower()
    assert "shipping" in result.pages[1].text.lower()


def test_extract_pdf_with_empty_page(tmp_path) -> None:
    path = tmp_path / "mixed.pdf"
    create_pdf(path, ["Page one has text.", ""])
    result = extract_pdf(path)
    assert result.page_count == 2
    assert result.pages[1].text == ""


def test_extract_pdf_rejects_encrypted_file(tmp_path) -> None:
    path = tmp_path / "secret.pdf"
    create_pdf(path, ["Confidential content"], password="secret")
    with pytest.raises(PasswordProtectedPDFError):
        extract_pdf(path)


def test_extract_pdf_rejects_corrupted_file(tmp_path) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not a real pdf")
    with pytest.raises(DocumentProcessingError):
        extract_pdf(path)


def test_extract_pdf_rejects_scanned_empty_pdf(tmp_path) -> None:
    path = tmp_path / "blank.pdf"
    create_pdf(path, [""])
    with pytest.raises(EmptyDocumentError):
        extract_pdf(path)


def test_extract_csv_flattens_rows_into_text(tmp_path) -> None:
    path = tmp_path / "catalog.csv"
    path.write_text(
        "product,price,stock\nWidget,19.99,42\nGadget,24.50,7\n",
        encoding="utf-8",
    )
    result = extract_csv(path)
    assert result.extractor == "csv"
    assert result.page_count == 1
    assert result.metadata["rows"] == "3"
    assert "product | price | stock" in result.pages[0].text
    assert "Gadget | 24.50 | 7" in result.pages[0].text


def test_extract_csv_rejects_empty_file(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        extract_csv(path)


def test_extract_docx_reads_paragraphs_from_package(tmp_path) -> None:
    path = tmp_path / "handbook.docx"
    path.write_bytes(docx_bytes(["Refund policy", "Refunds take five business days."]))
    result = extract_docx(path)
    assert result.extractor == "docx"
    assert result.page_count == 1
    assert result.metadata["paragraphs"] == "2"
    assert "Refund policy" in result.pages[0].text
    assert "Refunds take five business days." in result.pages[0].text


def test_extract_docx_rejects_invalid_package(tmp_path) -> None:
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04 not really a docx")
    with pytest.raises(DocumentProcessingError):
        extract_docx(path)


def test_extract_document_dispatches_by_type(tmp_path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("A meaningful paragraph.", encoding="utf-8")
    result = extract_document(path, "txt")
    assert result.pages[0].text == "A meaningful paragraph."
    with pytest.raises(DocumentProcessingError):
        extract_document(path, "xls")
