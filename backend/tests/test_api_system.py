"""System endpoint, security header, and rate limiting tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings


def test_health_reports_components(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    components = {component["name"]: component for component in body["components"]}
    assert components["database"]["status"] == "ok"
    assert components["vector_store"]["status"] == "ok"
    assert components["llm_provider"]["status"] == "ok"
    assert components["embedding_provider"]["status"] == "ok"


def test_health_is_degraded_without_keys(tmp_path) -> None:
    settings = make_settings(tmp_path, gemini_api_key=None, openai_api_key=None)
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"
        providers = client.get("/providers").json()
        assert providers["available_llm_providers"] == []
        query = client.post("/chat/query", json={"question": "What is this?"})
        assert query.status_code == 503
        assert query.json()["code"] == "provider_not_configured"


def test_providers_endpoint_never_exposes_secrets(client, settings) -> None:
    response = client.get("/providers")
    assert response.status_code == 200
    body = response.json()
    assert body["llm_provider"] == "gemini"
    assert body["embedding_signature"] == "gemini:gemini-embedding-001"
    assert body["available_llm_providers"] == ["gemini"]
    assert "test-gemini-key" not in response.text
    assert {provider["name"] for provider in body["providers"]} == {"openai", "gemini"}
    gemini = next(p for p in body["providers"] if p["name"] == "gemini")
    assert gemini["configured"] is True
    assert gemini["selected"] is True


def test_public_config(client) -> None:
    response = client.get("/config")
    assert response.status_code == 200
    body = response.json()
    assert body["app_name"] == "Intelligent Document Q&A"
    assert body["chunk_size"] == 300
    assert body["top_k"] == 3
    assert ".pdf" in body["supported_extensions"]
    assert "gemini_api_key" not in body


def test_root_and_docs(client) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["status"] == "running"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_request_id_header_and_security_headers(client) -> None:
    response = client.get("/health", headers={"X-Request-ID": "my-request-123"})
    assert response.headers["x-request-id"] == "my-request-123"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    generated = client.get("/health")
    assert generated.headers["x-request-id"]


def test_rate_limit_returns_429(tmp_path, fake_llm, fake_embedding) -> None:
    settings = make_settings(
        tmp_path,
        rate_limit_enabled=True,
        rate_limit_requests=3,
        rate_limit_window_seconds=60,
    )
    app = create_app(
        settings,
        llm_factory=lambda _settings, _name: fake_llm,
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as client:
        for _ in range(3):
            assert client.get("/documents").status_code == 200
        limited = client.get("/documents")
        assert limited.status_code == 429
        assert limited.json()["code"] == "rate_limit_exceeded"
        assert "retry-after" in limited.headers
        # Health checks are not rate limited so orchestrators can probe safely.
        assert client.get("/health").status_code == 200


def test_docs_can_be_disabled(tmp_path, fake_llm, fake_embedding) -> None:
    settings = make_settings(tmp_path, docs_enabled=False)
    app = create_app(
        settings,
        llm_factory=lambda _settings, _name: fake_llm,
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
