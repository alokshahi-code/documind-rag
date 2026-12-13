"""Upload validation and secure persistence tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.core.exceptions import (
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from app.utils.file_validation import (
    safe_unlink,
    sanitize_filename,
    save_upload,
    validate_upload_metadata,
)
from tests.conftest import docx_bytes


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("..\\..\\windows\\system32\\evil.pdf", "evil.pdf"),
        ("C:\\Users\\name\\report.pdf", "report.pdf"),
        ("...hidden.txt", "hidden.txt"),
        ("normal file.txt", "normal file.txt"),
    ],
)
def test_sanitize_filename_removes_paths(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_sanitize_filename_falls_back_for_empty_values() -> None:
    assert sanitize_filename(None, ".pdf") == "document.pdf"
    assert sanitize_filename("..", ".txt") == "document.txt"


def test_validate_extension_and_mime() -> None:
    name, extension, mime = validate_upload_metadata(
        "notes.txt", "text/plain", 10, max_size_bytes=100
    )
    assert (name, extension, mime) == ("notes.txt", ".txt", "text/plain")

    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_metadata("malware.exe", "application/octet-stream", 10, max_size_bytes=100)

    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_metadata("fake.txt", "application/pdf", 10, max_size_bytes=100)


def test_validate_size_limits() -> None:
    with pytest.raises(FileTooLargeError):
        validate_upload_metadata("big.txt", "text/plain", 101, max_size_bytes=100)
    with pytest.raises(EmptyDocumentError):
        validate_upload_metadata("empty.txt", "text/plain", 0, max_size_bytes=100)


def test_validate_docx_and_csv_metadata() -> None:
    name, extension, mime = validate_upload_metadata(
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        10,
        max_size_bytes=100,
    )
    assert name == "report.docx"
    assert extension == ".docx"
    assert mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    name, extension, mime = validate_upload_metadata(
        "rows.csv", "text/csv", 10, max_size_bytes=100
    )
    assert (name, extension, mime) == ("rows.csv", ".csv", "text/csv")

    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_metadata("report.docx", "text/plain", 10, max_size_bytes=100)


def test_save_upload_accepts_docx_and_rejects_fake_docx(tmp_path, make_upload) -> None:
    good = make_upload(
        docx_bytes(["Refund policy"]),
        "memo.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    saved = asyncio.run(save_upload(good, tmp_path, max_bytes=10_000, document_id="docx-1"))
    assert saved.path == tmp_path / "docx-1.docx"
    assert saved.file_type == "docx"

    bad = make_upload(b"definitely not a zip", "fake.docx", "application/octet-stream")
    with pytest.raises(UnsupportedFileTypeError):
        asyncio.run(save_upload(bad, tmp_path, max_bytes=10_000, document_id="docx-2"))
    assert not (tmp_path / "docx-2.docx").exists()


def test_save_upload_accepts_csv_and_rejects_binary_csv(tmp_path, make_upload) -> None:
    good = make_upload(b"a,b\n1,2\n", "rows.csv", "text/csv")
    saved = asyncio.run(save_upload(good, tmp_path, max_bytes=1_000, document_id="csv-1"))
    assert saved.path == tmp_path / "csv-1.csv"
    assert saved.file_type == "csv"

    bad = make_upload(b"\x00\x01binary", "fake.csv", "text/csv")
    with pytest.raises(UnsupportedFileTypeError):
        asyncio.run(save_upload(bad, tmp_path, max_bytes=1_000, document_id="csv-2"))


def test_save_upload_computes_hash_and_extension(tmp_path, make_upload) -> None:
    upload = make_upload(b"hello world", "notes.txt", "text/plain")
    saved = asyncio.run(
        save_upload(upload, tmp_path, max_bytes=100, document_id="doc-1")
    )
    assert saved.path == tmp_path / "doc-1.txt"
    assert saved.size_bytes == 11
    assert saved.file_type == "txt"
    assert saved.sha256 == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    assert saved.path.read_bytes() == b"hello world"


def test_save_upload_rejects_oversized_file_and_cleans_up(tmp_path, make_upload) -> None:
    upload = make_upload(b"x" * 50, "big.txt", "text/plain")
    with pytest.raises(FileTooLargeError):
        asyncio.run(save_upload(upload, tmp_path, max_bytes=10, document_id="doc-2"))
    assert list(tmp_path.iterdir()) == []


def test_save_upload_rejects_fake_pdf(tmp_path, make_upload) -> None:
    upload = make_upload(b"not a pdf", "fake.pdf", "application/pdf")
    with pytest.raises(UnsupportedFileTypeError):
        asyncio.run(save_upload(upload, tmp_path, max_bytes=100, document_id="doc-3"))
    assert list(tmp_path.iterdir()) == []


def test_save_upload_rejects_binary_txt(tmp_path, make_upload) -> None:
    upload = make_upload(b"\x00\x01\x02binary", "fake.txt", "text/plain")
    with pytest.raises(UnsupportedFileTypeError):
        asyncio.run(save_upload(upload, tmp_path, max_bytes=100, document_id="doc-4"))


def test_safe_unlink_blocks_path_traversal(tmp_path) -> None:
    root = tmp_path / "uploads"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    assert safe_unlink(outside, root) is False
    assert outside.exists()

    inside = root / "inside.txt"
    inside.write_text("ok", encoding="utf-8")
    assert safe_unlink(inside, root) is True
    assert not inside.exists()
