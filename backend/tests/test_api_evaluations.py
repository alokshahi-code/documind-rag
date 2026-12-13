"""Evaluation dataset, run, metrics, and history API tests."""

from __future__ import annotations

from tests.conftest import upload_txt


def _create_document(client) -> dict:
    response = upload_txt(
        client,
        content=(
            "REFUND POLICY\nCustomers may request a full refund within 30 days of purchase. "
            "Refunds are processed within five business days."
        ),
    )
    assert response.status_code == 201, response.text
    return response.json()["results"][0]["document"]


def _create_dataset(client, document_id: str, *, name: str = "Refund QA") -> dict:
    response = client.post(
        "/evaluations/datasets",
        json={
            "name": name,
            "description": "Refund-policy questions",
            "cases": [
                {
                    "question": "What is the refund window?",
                    "expected_answer": "requested information",
                    "expected_keywords": ["requested information"],
                    "expected_document_ids": [document_id],
                }
            ],
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_run_evaluation_persists_real_metrics_and_history(client):
    document = _create_document(client)
    dataset = _create_dataset(client, document["id"])

    assert client.get("/chat/sessions").json() == []

    run = client.post(
        f"/evaluations/datasets/{dataset['id']}/runs", json={"top_k": 3}
    )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["status"] == "completed"
    assert body["metrics"]["case_count"] == 1
    assert body["metrics"]["retrieval_hit_rate"] == 1.0
    assert body["metrics"]["citation_rate"] == 1.0
    assert body["metrics"]["keyword_recall"] == 1.0
    assert body["metrics"]["answer_f1"] is not None
    assert body["metrics"]["answer_f1"] > 0
    assert body["metrics"]["insufficient_context_rate"] == 0.0
    assert body["results"][0]["sources"]
    assert body["results"][0]["sources"][0]["document_id"] == document["id"]

    # Running an evaluation must not create chat history.
    assert client.get("/chat/sessions").json() == []

    history = client.get("/evaluations/runs", params={"dataset_id": dataset["id"]})
    assert history.status_code == 200
    assert len(history.json()) == 1
    assert history.json()[0]["metrics"]["case_count"] == 1

    detail = client.get(f"/evaluations/runs/{body['id']}")
    assert detail.status_code == 200
    assert detail.json()["results"][0]["metrics"]["grounding_score"] is not None


def test_add_cases_and_reject_duplicate_dataset_name(client):
    document = _create_document(client)
    dataset = _create_dataset(client, document["id"])

    added = client.post(
        f"/evaluations/datasets/{dataset['id']}/cases",
        json={
            "cases": [
                {
                    "question": "How long does a refund take?",
                    "expected_keywords": ["five business days"],
                }
            ]
        },
    )
    assert added.status_code == 200, added.text
    assert added.json()["case_count"] == 2

    duplicate = client.post(
        "/evaluations/datasets",
        json={"name": "Refund QA", "cases": [{"question": "Another question?"}]},
    )
    assert duplicate.status_code == 422
    assert duplicate.json()["code"] == "validation_error"


def test_dataset_crud_and_unknown_run(client):
    document = _create_document(client)
    dataset = _create_dataset(client, document["id"])

    listed = client.get("/evaluations/datasets")
    assert listed.status_code == 200
    assert listed.json()[0]["case_count"] == 1

    fetched = client.get(f"/evaluations/datasets/{dataset['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["cases"][0]["question"] == "What is the refund window?"

    missing = client.get("/evaluations/datasets/missing")
    assert missing.status_code == 404
    assert missing.json()["code"] == "evaluation_dataset_not_found"

    assert client.delete(f"/evaluations/datasets/{dataset['id']}").status_code == 204
    assert client.get(f"/evaluations/datasets/{dataset['id']}").status_code == 404
    assert client.get("/evaluations/runs/missing").status_code == 404


def test_run_detail_tolerates_malformed_stored_json(client):
    from sqlalchemy import select

    from app.database.models import EvaluationResult

    document = _create_document(client)
    dataset = _create_dataset(client, document["id"])
    run = client.post(f"/evaluations/datasets/{dataset['id']}/runs").json()

    with client.app.state.container.database.session() as session:
        result = session.scalars(select(EvaluationResult)).first()
        assert result is not None
        result.sources_json = "{not valid json"
        result.metrics_json = "[not an object]"

    detail = client.get(f"/evaluations/runs/{run['id']}")
    assert detail.status_code == 200, detail.text
    case = detail.json()["results"][0]
    assert case["sources"] == []
    assert case["metrics"] == {}

