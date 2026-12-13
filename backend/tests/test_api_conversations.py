"""Conversation rename, delete, and reopen API tests."""

from __future__ import annotations

from tests.conftest import upload_txt


def test_rename_conversation_and_reload(client):
    upload = upload_txt(client)
    assert upload.status_code == 201
    answer = client.post(
        "/chat/query",
        json={"question": "What is the refund policy?", "session_id": None},
    )
    assert answer.status_code == 200, answer.text
    session_id = answer.json()["session_id"]

    renamed = client.patch(
        f"/chat/sessions/{session_id}", json={"title": "  Refund   questions  "}
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["title"] == "Refund questions"
    assert renamed.json()["message_count"] == 2

    detail = client.get(f"/chat/sessions/{session_id}")
    assert detail.status_code == 200
    assert detail.json()["title"] == "Refund questions"
    assert len(detail.json()["messages"]) == 2


def test_rename_unknown_session_returns_404(client):
    response = client.patch("/chat/sessions/missing", json={"title": "New title"})
    assert response.status_code == 404
    assert response.json()["code"] == "chat_session_not_found"


def test_rename_rejects_blank_title(client):
    created = client.post("/chat/sessions", json={"title": "Original"})
    session_id = created.json()["id"]
    response = client.patch(f"/chat/sessions/{session_id}", json={"title": "   "})
    assert response.status_code == 422


def test_delete_then_reopen_fails_cleanly(client):
    created = client.post("/chat/sessions", json={"title": "Temporary"})
    session_id = created.json()["id"]
    assert client.delete(f"/chat/sessions/{session_id}").status_code == 204
    assert client.get(f"/chat/sessions/{session_id}").status_code == 404
    assert all(
        session["id"] != session_id
        for session in client.get("/chat/sessions").json()
    )
