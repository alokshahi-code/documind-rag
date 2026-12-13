"""Document summarization endpoint tests."""

from __future__ import annotations

from tests.conftest import create_pdf, upload_file


def _upload_text(client, filename: str, content: str) -> dict:
    response = client.post(
        "/documents/upload",
        files=[upload_file(filename, content.encode("utf-8"), "text/plain")],
    )
    assert response.status_code == 201, response.text
    return response.json()["results"][0]["document"]


def _upload_pdf(client, tmp_path, pages: list[str], filename: str) -> dict:
    path = tmp_path / filename
    create_pdf(path, pages)
    response = client.post(
        "/documents/upload",
        files=[upload_file(filename, path.read_bytes(), "application/pdf")],
    )
    assert response.status_code == 201, response.text
    return response.json()["results"][0]["document"]


def test_summarize_multiple_documents(client):
    first = _upload_text(
        client,
        "policy.txt",
        "REFUND POLICY\nCustomers may request a full refund within 30 days of purchase. "
        "Refunds are processed within five business days.",
    )
    second = _upload_text(
        client,
        "shipping.txt",
        "SHIPPING\nStandard shipping takes three to five business days. "
        "Expedited shipping takes one business day.",
    )

    response = client.post(
        "/summaries",
        json={
            "document_ids": [first["id"], second["id"]],
            "style": "short",
            "granularity": "document",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["summary"]
    assert body["style"] == "short"
    assert body["granularity"] == "document"
    assert {item["document_id"] for item in body["documents"]} == {
        first["id"],
        second["id"],
    }
    assert len(body["sections"]) == 2
    assert body["provider"] == "gemini"


def test_page_summary_reports_real_page_ranges(client, tmp_path):
    document = _upload_pdf(
        client,
        tmp_path,
        ["First page about refunds.", "Second page about shipping.", "Third page about returns."],
        "manual.pdf",
    )
    response = client.post(
        "/summaries",
        json={
            "document_ids": [document["id"]],
            "style": "medium",
            "granularity": "page",
        },
    )
    assert response.status_code == 200, response.text
    sections = response.json()["sections"]
    assert len(sections) == 2
    assert sections[0]["page_start"] == 1
    assert sections[0]["page_end"] == 2
    assert sections[1]["page_start"] == 3
    assert sections[1]["page_end"] == 3


def test_section_summary_detects_headings(client):
    document = _upload_text(
        client,
        "sections.txt",
        "REFUND POLICY\nCustomers may request a full refund within 30 days of purchase. "
        "Refunds are processed within five business days of approval.\n\n"
        "SHIPPING\nStandard shipping takes three to five business days. "
        "Expedited shipping takes one business day and costs extra.",
    )
    response = client.post(
        "/summaries",
        json={
            "document_ids": [document["id"]],
            "style": "medium",
            "granularity": "section",
        },
    )
    assert response.status_code == 200, response.text
    labels = [section["label"] for section in response.json()["sections"]]
    assert any("REFUND POLICY" in label for label in labels)
    assert any("SHIPPING" in label for label in labels)


def test_multi_granularity_summarizes_each_document(client):
    first = _upload_text(client, "one.txt", "Alpha document discusses refunds and returns.")
    second = _upload_text(client, "two.txt", "Beta document discusses shipping and delivery.")
    response = client.post(
        "/summaries",
        json={
            "document_ids": [first["id"], second["id"]],
            "style": "detailed",
            "granularity": "multi",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["sections"]) == 2
    assert body["summary"]
    assert len(body["documents"]) == 2


def test_page_range_requires_single_document(client):
    first = _upload_text(client, "a.txt", "Alpha refund policy content.")
    second = _upload_text(client, "b.txt", "Beta shipping policy content.")
    response = client.post(
        "/summaries",
        json={
            "document_ids": [first["id"], second["id"]],
            "page_start": 1,
            "page_end": 1,
        },
    )
    assert response.status_code == 422


def test_summary_unknown_document_returns_404(client):
    response = client.post("/summaries", json={"document_ids": ["missing"]})
    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
