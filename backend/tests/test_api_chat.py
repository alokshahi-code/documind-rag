"""Chat, retrieval, citation, streaming, and conversation API tests."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import create_app
from app.prompts.rag_prompt import INSUFFICIENT_CONTEXT_ANSWER
from tests.conftest import (
    FailingLLMProvider,
    make_settings,
    upload_file,
    upload_txt,
)


def _query(client, payload: dict, path: str = "/chat/query"):
    return client.post(path, json=payload)


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].lstrip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_query_without_documents_returns_insufficient_answer(client, fake_llm) -> None:
    response = _query(client, {"question": "What is the refund policy?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert body["insufficient_context"] is True
    assert body["sources"] == []
    assert body["session_id"]
    assert fake_llm.calls == 0


def test_grounded_query_returns_answer_and_citations(client, fake_llm) -> None:
    uploaded = upload_txt(client).json()["results"][0]["document"]
    response = _query(client, {"question": "How many days do customers have for a refund?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["insufficient_context"] is False
    assert "faq.txt" in body["answer"]
    assert body["sources"]
    source = body["sources"][0]
    assert source["document_id"] == uploaded["id"]
    assert source["filename"] == "faq.txt"
    assert source["page_number"] == 1
    assert source["label"] == "S1"
    assert 0.0 <= source["similarity"] <= 1.0
    assert body["provider"] == "gemini"
    assert body["model"] == "fake-grounded-llm"
    assert body["latency_ms"] >= 0
    assert fake_llm.calls == 1
    assert "Retrieved Context" in fake_llm.prompts[0]
    assert "faq.txt" in fake_llm.prompts[0]
    assert "How many days" in fake_llm.prompts[0]


def test_debug_mode_returns_retrieved_chunks(client) -> None:
    upload_txt(client)
    body = _query(
        client,
        {"question": "Explain the refund window", "debug": True, "top_k": 2},
    ).json()
    assert body["retrieval"]
    chunk = body["retrieval"][0]
    assert chunk["rank"] == 1
    assert chunk["text"]
    assert chunk["filename"] == "faq.txt"
    assert chunk["similarity"] >= 0

    without_debug = _query(client, {"question": "Explain the refund window"}).json()
    assert without_debug["retrieval"] is None


def test_document_specific_filtering(client) -> None:
    first = upload_txt(client).json()["results"][0]["document"]
    second_response = client.post(
        "/documents/upload",
        files=[
            upload_file(
                "warranty.txt",
                b"WARRANTY. The hardware warranty covers manufacturing defects for two years.",
                "text/plain",
            )
        ],
    )
    second = second_response.json()["results"][0]["document"]
    body = _query(
        client,
        {
            "question": "What does the warranty cover?",
            "document_ids": [second["id"]],
            "debug": True,
        },
    ).json()
    assert body["sources"]
    assert {source["document_id"] for source in body["sources"]} == {second["id"]}
    assert body["sources"][0]["filename"] == "warranty.txt"
    assert first["id"] != second["id"]


def test_unknown_document_filter_returns_404(client) -> None:
    upload_txt(client)
    response = _query(
        client,
        {"question": "What is covered?", "document_ids": ["missing-document-id"]},
    )
    assert response.status_code == 404
    body = response.json()
    assert body["code"] == "document_not_found"
    assert body["details"]["missing_document_ids"] == ["missing-document-id"]


def test_similarity_threshold_can_produce_insufficient_context(client) -> None:
    upload_txt(client)
    response = _query(
        client,
        {
            "question": "Completely unrelated question about astrophysics quasars",
            "similarity_threshold": 1.0,
        },
    )
    assert response.status_code == 200
    assert response.json()["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert response.json()["insufficient_context"] is True


def test_auto_citation_footer_when_model_omits_filename(no_citation_client) -> None:
    upload_txt(no_citation_client)
    body = _query(
        no_citation_client, {"question": "How long is the refund window?"}
    ).json()
    assert body["answer"].startswith("The refund window is 30 days.")
    assert "Sources:" in body["answer"]
    assert "faq.txt" in body["answer"]


def test_conversation_history_is_persisted_and_can_be_cleared(client) -> None:
    upload_txt(client)
    first = _query(client, {"question": "What is the refund window?"}).json()
    session_id = first["session_id"]

    second = _query(
        client,
        {"question": "And how long does shipping take?", "session_id": session_id},
    ).json()
    assert second["session_id"] == session_id

    messages = client.get(f"/chat/sessions/{session_id}/messages").json()
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert messages[0]["content"] == "What is the refund window?"
    assert messages[1]["sources"]
    assert messages[1]["provider"] == "gemini"

    sessions = client.get("/chat/sessions").json()
    assert any(session["id"] == session_id for session in sessions)

    detail = client.get(f"/chat/sessions/{session_id}").json()
    assert detail["message_count"] == 4

    cleared = client.delete(f"/chat/sessions/{session_id}/messages")
    assert cleared.status_code == 200
    assert cleared.json()["deleted_messages"] == 4
    assert client.get(f"/chat/sessions/{session_id}/messages").json() == []

    assert client.delete(f"/chat/sessions/{session_id}").status_code == 204
    assert client.get(f"/chat/sessions/{session_id}").status_code == 404


def test_create_session_endpoint(client) -> None:
    response = client.post("/chat/sessions", json={"title": "  My research  "})
    assert response.status_code == 201
    assert response.json()["title"] == "My research"
    assert response.json()["message_count"] == 0


def test_streaming_query_emits_sources_tokens_and_done(client) -> None:
    upload_txt(client)
    response = client.post(
        "/chat/stream",
        json={"question": "How many days do customers have for a refund?"},
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert "token" in names
    assert names[-1] == "done"

    sources_event = events[0][1]
    assert sources_event["sources"]
    tokens = "".join(
        str(data.get("text", "")) for name, data in events if name == "token"
    )
    assert "faq.txt" in tokens
    done = events[-1][1]
    assert done["session_id"]
    assert done["message_id"]
    assert done["sources"]
    assert done["insufficient_context"] is False

    session_messages = client.get(f"/chat/sessions/{done['session_id']}/messages").json()
    assert len(session_messages) == 2
    assert session_messages[1]["content"] == tokens.strip()


def test_streaming_without_documents(client) -> None:
    response = client.post("/chat/stream", json={"question": "Any information at all?"})
    assert response.status_code == 200
    events = _parse_sse(response.text)
    names = [name for name, _ in events]
    assert names == ["sources", "token", "done"]
    assert events[1][1]["text"] == INSUFFICIENT_CONTEXT_ANSWER


def test_provider_failure_returns_502(tmp_path, fake_embedding) -> None:
    app = create_app(
        make_settings(tmp_path),
        llm_factory=lambda _settings, _name: FailingLLMProvider(),
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as client:
        upload_txt(client)
        response = client.post(
            "/chat/query", json={"question": "What is the refund window?"}
        )
        assert response.status_code == 502
        body = response.json()
        assert body["code"] == "provider_request_failed"
        assert "upstream" not in body["detail"].lower()
        assert body["request_id"] != "-"


def test_streaming_provider_failure_emits_error_event(tmp_path, fake_embedding) -> None:
    app = create_app(
        make_settings(tmp_path),
        llm_factory=lambda _settings, _name: FailingLLMProvider(),
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as client:
        upload_txt(client)
        response = client.post(
            "/chat/stream", json={"question": "What is the refund window?"}
        )
        assert response.status_code == 200
        events = _parse_sse(response.text)
        assert [name for name, _ in events] == ["sources", "error"]
        assert "failed" in events[-1][1]["message"].lower()


def test_query_validation(client) -> None:
    short = _query(client, {"question": "a"})
    assert short.status_code == 422
    assert short.json()["code"] == "request_validation_error"

    bad_top_k = _query(client, {"question": "valid question", "top_k": 0})
    assert bad_top_k.status_code == 422

    bad_threshold = _query(
        client, {"question": "valid question", "similarity_threshold": 2.0}
    )
    assert bad_threshold.status_code == 422

    bad_provider = _query(
        client, {"question": "valid question", "llm_provider": "anthropic"}
    )
    assert bad_provider.status_code == 422

    missing = client.post("/chat/query", json={})
    assert missing.status_code == 422
