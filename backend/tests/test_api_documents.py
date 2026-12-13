"""Document API tests: upload, listing, filtering, deletion, and validation."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import (
    create_pdf,
    docx_bytes,
    make_settings,
    upload_file,
    upload_txt,
)


def test_upload_txt_returns_ready_document(client) -> None:
    response = upload_txt(client)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["succeeded"] == 1
    item = body["results"][0]
    assert item["status"] == "created"
    document = item["document"]
    assert str(UUID(document["id"])) == document["id"]
    assert document["status"] == "ready"
    assert document["file_type"] == "txt"
    assert document["page_count"] == 1
    assert document["chunk_count"] >= 1
    assert document["compatible_with_current_embedding"] is True

    listed = client.get("/documents").json()
    assert len(listed) == 1
    assert listed[0]["id"] == document["id"]

    fetched = client.get(f"/documents/{document['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["original_filename"] == "faq.txt"


def test_upload_docx_and_csv_are_ingested(client) -> None:
    docx = upload_file(
        "handbook.docx",
        docx_bytes(["Employee handbook", "Refunds are approved within five days."]),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    response = client.post("/documents/upload", files=[docx])
    assert response.status_code == 201, response.text
    document = response.json()["results"][0]["document"]
    assert document["status"] == "ready"
    assert document["file_type"] == "docx"

    csv = upload_file(
        "catalog.csv",
        b"product,price\nWidget,19.99\nGadget,24.50\n",
        "text/csv",
    )
    response = client.post("/documents/upload", files=[csv])
    assert response.status_code == 201, response.text
    document = response.json()["results"][0]["document"]
    assert document["status"] == "ready"
    assert document["file_type"] == "csv"

    preview = client.get(f"/documents/{document['id']}/preview").json()
    assert "Widget | 19.99" in preview["pages"][0]["text"]


def test_upload_pdf_preserves_pages(client, tmp_path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    create_pdf(
        pdf_path,
        [
            "REFUND POLICY. Customers may request a full refund within 30 days.",
            "SHIPPING POLICY. Standard shipping takes three to five business days.",
        ],
    )
    response = client.post(
        "/documents/upload",
        files=[upload_file("policy.pdf", pdf_path.read_bytes(), "application/pdf")],
    )
    assert response.status_code == 201, response.text
    document = response.json()["results"][0]["document"]
    assert document["page_count"] == 2
    assert document["chunk_count"] >= 1


def test_duplicate_upload_is_rejected(client) -> None:
    assert upload_txt(client).status_code == 201
    duplicate = upload_txt(client)
    assert duplicate.status_code == 409
    body = duplicate.json()
    assert body["duplicates"] == 1
    assert body["results"][0]["existing_document_id"]


def test_multi_file_upload_partial_success(client) -> None:
    response = client.post(
        "/documents/upload",
        files=[
            upload_file("good.txt", b"Useful document content.", "text/plain"),
            upload_file("bad.exe", b"binary", "application/octet-stream"),
        ],
    )
    assert response.status_code == 207
    body = response.json()
    assert body["succeeded"] == 1
    assert body["failed"] == 1
    statuses = {item["filename"]: item["status"] for item in body["results"]}
    assert statuses["good.txt"] == "created"
    assert statuses["bad.exe"] == "failed"


def test_unsupported_extension_and_mime(client) -> None:
    response = client.post(
        "/documents/upload",
        files=[upload_file("notes.md", b"content", "text/markdown")],
    )
    assert response.status_code == 415
    assert response.json()["code"] == "unsupported_file_type"

    mismatch = client.post(
        "/documents/upload",
        files=[upload_file("notes.txt", b"content", "application/pdf")],
    )
    assert mismatch.status_code == 415


def test_empty_and_binary_txt_files(client) -> None:
    empty = client.post(
        "/documents/upload",
        files=[upload_file("empty.txt", b"", "text/plain")],
    )
    assert empty.status_code == 422

    binary = client.post(
        "/documents/upload",
        files=[upload_file("binary.txt", b"\x00\x01\x02\x03data", "text/plain")],
    )
    assert binary.status_code == 415


def test_corrupted_and_encrypted_pdf(client, tmp_path) -> None:
    corrupt = client.post(
        "/documents/upload",
        files=[upload_file("broken.pdf", b"%PDF-1.7 not really", "application/pdf")],
    )
    assert corrupt.status_code == 422
    assert corrupt.json()["results"][0]["status"] == "failed"

    encrypted_path = tmp_path / "secret.pdf"
    create_pdf(encrypted_path, ["Top secret document"], password="secret")
    encrypted = client.post(
        "/documents/upload",
        files=[upload_file("secret.pdf", encrypted_path.read_bytes(), "application/pdf")],
    )
    assert encrypted.status_code == 422
    message = encrypted.json()["results"][0]["message"].lower()
    assert "password" in message or "encrypted" in message


def test_path_traversal_filename_is_sanitized(client) -> None:
    response = client.post(
        "/documents/upload",
        files=[upload_file("../../evil.txt", b"safe content", "text/plain")],
    )
    assert response.status_code == 201
    document = response.json()["results"][0]["document"]
    assert document["original_filename"] == "evil.txt"
    container = client.app.state.container
    stored = list(container.settings.upload_directory.iterdir())
    assert len(stored) == 1
    assert stored[0].parent == container.settings.upload_directory


def test_oversized_upload_is_rejected(tmp_path, fake_llm, fake_embedding) -> None:
    settings = make_settings(tmp_path, max_file_size_mb=1)
    app = create_app(
        settings,
        llm_factory=lambda _settings, _name: fake_llm,
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as client:
        response = client.post(
            "/documents/upload",
            files=[upload_file("large.txt", b"A" * (1_300_000), "text/plain")],
        )
        assert response.status_code == 413
        assert response.json()["code"] == "file_too_large"


def test_delete_document_removes_vectors_and_file(client) -> None:
    response = upload_txt(client)
    document = response.json()["results"][0]["document"]
    container = client.app.state.container
    signature = container.settings.embedding_signature
    assert container.vector_store.count(signature) == document["chunk_count"]

    deleted = client.delete(f"/documents/{document['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/documents/{document['id']}").status_code == 404
    assert container.vector_store.count(signature) == 0
    assert list(container.settings.upload_directory.iterdir()) == []


def test_unknown_document_returns_404(client) -> None:
    response = client.get("/documents/does-not-exist")
    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
    assert response.json()["request_id"] != "-"
    assert client.delete("/documents/does-not-exist").status_code == 404


def test_list_documents_empty(client) -> None:
    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == []
