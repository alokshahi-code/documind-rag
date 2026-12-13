"""Multi-document comparison endpoint tests."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.comparison_service import ComparisonService
from tests.conftest import FakeLLMProvider, make_settings, upload_file


class JsonComparisonLLM(FakeLLMProvider):
    """Returns a deterministic structured comparison for parser tests."""

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float | None = None) -> str:
        self.calls += 1
        self.prompts.append(system_prompt)
        if "Required JSON shape" in system_prompt:
            return json.dumps(
                {
                    "similarities": ["Both documents describe a refund policy [S1]."],
                    "differences": [
                        {
                            "document": "alpha.txt",
                            "statement": "Alpha allows refunds within 30 days [S1].",
                        },
                        {
                            "document": "beta.txt",
                            "statement": "Beta allows refunds within 14 days [S2].",
                        },
                    ],
                    "missing_information": ["Neither document describes gift-card refunds."],
                }
            )
        return "Overall: the two documents differ on the refund window."


def _upload_pair(client) -> tuple[dict, dict]:
    response = client.post(
        "/documents/upload",
        files=[
            upload_file(
                "alpha.txt",
                b"REFUND POLICY\nAlpha refunds are available within 30 days of purchase.",
                "text/plain",
            ),
            upload_file(
                "beta.txt",
                b"REFUND POLICY\nBeta refunds are available within 14 days of purchase.",
                "text/plain",
            ),
        ],
    )
    assert response.status_code == 201, response.text
    documents = [item["document"] for item in response.json()["results"]]
    return documents[0], documents[1]


def test_comparison_returns_structured_cited_findings(tmp_path, fake_embedding):
    llm = JsonComparisonLLM()
    app = create_app(
        make_settings(tmp_path),
        llm_factory=lambda _settings, _name: llm,
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as client:
        first, second = _upload_pair(client)
        response = client.post(
            "/comparisons",
            json={
                "document_ids": [first["id"], second["id"]],
                "aspects": ["refund policy"],
                "top_k": 3,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["documents"]) == 2
    assert len(body["aspects"]) == 1
    aspect = body["aspects"][0]
    assert aspect["aspect"] == "refund policy"
    assert aspect["similarities"]
    assert len(aspect["differences"]) == 2
    labels = {item["filename"]: item["citation_labels"] for item in aspect["differences"]}
    assert labels["alpha.txt"] == ["S1"]
    assert labels["beta.txt"] == ["S2"]
    assert aspect["missing_information"]
    assert len(aspect["sources"]) >= 2
    assert all(source["chunk_id"] for source in aspect["sources"])
    assert body["overall_summary"].startswith("Overall:")
    assert not body["warnings"]


def test_comparison_preserves_unstructured_output(client):
    first_response = client.post(
        "/documents/upload",
        files=[upload_file("one.txt", b"Refund policy is 30 days.", "text/plain")],
    )
    second_response = client.post(
        "/documents/upload",
        files=[upload_file("two.txt", b"Refund policy is 14 days.", "text/plain")],
    )
    first = first_response.json()["results"][0]["document"]
    second = second_response.json()["results"][0]["document"]
    response = client.post(
        "/comparisons",
        json={"document_ids": [first["id"], second["id"]], "aspects": ["refund"]},
    )
    assert response.status_code == 200, response.text
    aspect = response.json()["aspects"][0]
    assert aspect["raw_analysis"]
    assert response.json()["warnings"]


def test_comparison_json_parser_tolerates_fences_and_trailing_commas():
    parsed = ComparisonService._parse_json(
        'Here is the comparison:\n```json\n'
        '{"similarities": ["Both need a receipt",], '
        '"differences": [{"document": "a.txt", "statement": "30 days [S1]"}],}\n'
        "```\nAnything else?"
    )
    assert parsed == {
        "similarities": ["Both need a receipt"],
        "differences": [{"document": "a.txt", "statement": "30 days [S1]"}],
    }


def test_comparison_extracts_comma_separated_citation_labels():
    from app.schemas.chat import SourceReference

    sources = [
        SourceReference(
            label=f"S{index}",
            document_id=f"doc-{index}",
            filename="a.txt",
            chunk_id=f"chunk-{index}",
            similarity=0.5,
            snippet="text",
        )
        for index in (1, 2, 3)
    ]
    labels = ComparisonService._cited_labels(
        "Refunds are allowed [S1, S3] but shipping is separate [s2].",
        sources,
    )
    assert labels == ["S1", "S3", "S2"]
    assert ComparisonService._cited_labels("No citations here.", sources) == []


def test_comparison_requires_two_documents(client):
    upload = client.post(
        "/documents/upload",
        files=[upload_file("solo.txt", b"Refund policy is 30 days.", "text/plain")],
    )
    document = upload.json()["results"][0]["document"]
    response = client.post("/comparisons", json={"document_ids": [document["id"]]})
    assert response.status_code == 422


def test_comparison_unknown_document_returns_404(client):
    response = client.post(
        "/comparisons", json={"document_ids": ["a", "b"], "aspects": ["refund"]}
    )
    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
