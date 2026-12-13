"""Document page preview and secure download tests."""

from __future__ import annotations

from tests.conftest import create_pdf, upload_file


def _upload_pdf(client, tmp_path, pages: list[str], name: str = "manual.pdf"):
    path = tmp_path / name
    create_pdf(path, pages)
    response = client.post(
        "/documents/upload",
        files=[upload_file(name, path.read_bytes(), "application/pdf")],
    )
    assert response.status_code == 201, response.text
    return response.json()["results"][0]["document"]


def test_preview_returns_real_page_text_and_highlight(client, tmp_path):
    document = _upload_pdf(
        client,
        tmp_path,
        ["Refund policy applies within 30 days.", "Shipping takes five days."],
    )

    preview = client.get(
        f"/documents/{document['id']}/preview",
        params={"page": 1, "highlight": "30 days"},
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["page_count"] == 2
    assert body["pages"][0]["page_number"] == 1
    assert "30 days" in body["pages"][0]["text"]
    assert body["highlights"]
    highlight = body["highlights"][0]
    text = body["pages"][0]["text"]
    assert text[highlight["start"] : highlight["end"]].lower() == "30 days"


def test_preview_all_pages_is_bounded(client, tmp_path):
    document = _upload_pdf(
        client,
        tmp_path,
        ["Page one content.", "Page two content.", "Page three content."],
        "three.pdf",
    )
    preview = client.get(f"/documents/{document['id']}/preview", params={"max_pages": 2})
    assert preview.status_code == 200
    body = preview.json()
    assert len(body["pages"]) == 2
    assert body["truncated"] is True


def test_download_returns_original_bytes(client, tmp_path):
    path = tmp_path / "download.txt"
    content = b"Downloadable refund policy: 30 days."
    path.write_bytes(content)
    upload = client.post(
        "/documents/upload",
        files=[upload_file("download.txt", content, "text/plain")],
    )
    document_id = upload.json()["results"][0]["document"]["id"]

    response = client.get(f"/documents/{document_id}/download")
    assert response.status_code == 200
    assert response.content == content
    assert "attachment" in response.headers["content-disposition"]
    assert "download.txt" in response.headers["content-disposition"]


def test_preview_missing_document_returns_404(client):
    response = client.get("/documents/missing/preview")
    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
