"""Provider factory and SDK integration tests with mocked HTTP clients."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.core.exceptions import ProviderConfigurationError, ProviderRequestError
from app.llm.gemini_provider import GeminiEmbeddingProvider, GeminiLLMProvider
from app.llm.openai_provider import OpenAIEmbeddingProvider, OpenAILLMProvider
from app.llm.provider_factory import (
    create_embedding_provider,
    create_llm_provider,
    provider_catalog,
)
from app.llm.retry import retry_call
from tests.conftest import make_settings


def test_factory_rejects_unknown_provider(tmp_path) -> None:
    settings = make_settings(tmp_path)
    with pytest.raises(ProviderConfigurationError):
        create_llm_provider(settings, "anthropic")


def test_factory_requires_api_key(tmp_path) -> None:
    settings = make_settings(tmp_path, gemini_api_key=None, openai_api_key=None)
    with pytest.raises(ProviderConfigurationError) as exc:
        create_llm_provider(settings, "gemini")
    assert "GEMINI_API_KEY" in exc.value.message
    with pytest.raises(ProviderConfigurationError):
        create_embedding_provider(settings, "openai")


def test_provider_catalog_never_contains_keys(tmp_path) -> None:
    settings = make_settings(tmp_path, openai_api_key="sk-secret-value")
    catalog = provider_catalog(settings)
    assert catalog[0]["configured"] is True
    assert "sk-secret-value" not in str(catalog)
    assert {item["name"] for item in catalog} == {"openai", "gemini"}


def test_openai_generate_and_embedding_requests(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, openai_api_key="sk-test")
    llm = OpenAILLMProvider(settings)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  grounded answer  "))]
    )
    create = MagicMock(return_value=completion)
    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    assert llm.generate("system", "user") == "grounded answer"
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == settings.openai_llm_model
    assert kwargs["messages"][0]["role"] == "system"
    assert kwargs["temperature"] == 0.0

    embeddings = OpenAIEmbeddingProvider(settings)
    embedding_response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.3, 0.4]),
            SimpleNamespace(index=0, embedding=[0.1, 0.2]),
        ]
    )

    def embed_side_effect(*, model, input, encoding_format):  # noqa: A002
        if len(input) == 1:
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])])
        return embedding_response

    embed_create = MagicMock(side_effect=embed_side_effect)
    monkeypatch.setattr(
        embeddings,
        "_client",
        SimpleNamespace(embeddings=SimpleNamespace(create=embed_create)),
    )
    vectors = embeddings.embed_documents(["one", "two"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert embeddings.embed_query("query") == [0.1, 0.2]


def test_openai_generate_json_requests_json_mode(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, openai_api_key="sk-test")
    llm = OpenAILLMProvider(settings)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"similarities": []}'))]
    )
    create = MagicMock(return_value=completion)
    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    assert llm.generate_json("system", "user") == '{"similarities": []}'
    assert create.call_args.kwargs["response_format"] == {"type": "json_object"}
    assert create.call_args.kwargs["max_tokens"] == settings.llm_json_max_output_tokens


def test_openai_stream(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, openai_api_key="sk-test")
    llm = OpenAILLMProvider(settings)
    events = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
        SimpleNamespace(choices=[]),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: iter(events)))
    )
    monkeypatch.setattr(llm, "_client", client)
    assert "".join(llm.stream("system", "user")) == "Hello world"


def test_openai_errors_are_wrapped(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, openai_api_key="sk-test")
    llm = OpenAILLMProvider(settings)

    def explode(**_):
        raise RuntimeError("upstream detail that must not reach users")

    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=explode))),
    )
    with pytest.raises(ProviderRequestError) as exc:
        llm.generate("system", "user")
    assert "upstream detail" not in exc.value.message


def test_gemini_generate_stream_and_embeddings(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, gemini_api_key="gemini-test")
    llm = GeminiLLMProvider(settings)
    models = SimpleNamespace(
        generate_content=lambda **_: SimpleNamespace(text=" gemini answer "),
        generate_content_stream=lambda **_: iter(
            [SimpleNamespace(text="Hello "), SimpleNamespace(text="Gemini"), SimpleNamespace(text=None)]
        ),
    )
    monkeypatch.setattr(llm, "_client", SimpleNamespace(models=models))
    assert llm.generate("system", "user") == "gemini answer"
    assert "".join(llm.stream("system", "user")) == "Hello Gemini"


def test_gemini_generate_json_sets_response_mime_type(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, gemini_api_key="gemini-test")
    llm = GeminiLLMProvider(settings)
    captured: dict[str, object] = {}

    def generate_side_effect(*, model, contents, config):  # noqa: ARG001
        captured["config"] = config
        return SimpleNamespace(text='{"similarities": []}')

    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(models=SimpleNamespace(generate_content=generate_side_effect)),
    )
    assert llm.generate_json("system", "user") == '{"similarities": []}'
    config = captured["config"]
    assert config.response_mime_type == "application/json"
    assert config.max_output_tokens == settings.llm_json_max_output_tokens

    embedding = GeminiEmbeddingProvider(settings)

    def embed_side_effect(*, model, contents, config):  # noqa: ARG001
        vectors = [[0.1, 0.2], [0.3, 0.4]]
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=vector) for vector in vectors[: len(contents)]
            ]
        )

    embedding_models = SimpleNamespace(embed_content=embed_side_effect)
    monkeypatch.setattr(embedding, "_client", SimpleNamespace(models=embedding_models))
    assert embedding.embed_documents(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert embedding.embed_query("q") == [0.1, 0.2]
    assert embedding.signature.startswith("gemini:gemini-embedding-001")


class _FakeHttpError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def test_gemini_unavailable_model_returns_actionable_error(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, gemini_api_key="gemini-test")
    llm = GeminiLLMProvider(settings)
    calls = {"count": 0}

    def explode(**_):
        calls["count"] += 1
        raise _FakeHttpError(404, "upstream detail: models/gemini-2.5-flash is retired")

    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(models=SimpleNamespace(generate_content=explode)),
    )
    with pytest.raises(ProviderRequestError) as exc:
        llm.generate("system", "user")

    message = exc.value.message
    assert llm.model in message
    assert "not available" in message
    assert "upstream detail" not in message
    assert calls["count"] == 1


def test_gemini_stream_unavailable_model_returns_actionable_error(
    tmp_path, monkeypatch
) -> None:
    settings = make_settings(tmp_path, gemini_api_key="gemini-test")
    llm = GeminiLLMProvider(settings)

    def explode(**_):
        raise _FakeHttpError(404, "upstream detail: model is retired")

    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(models=SimpleNamespace(generate_content_stream=explode)),
    )
    with pytest.raises(ProviderRequestError) as exc:
        list(llm.stream("system", "user"))

    assert "not available" in exc.value.message
    assert "upstream detail" not in exc.value.message


def test_gemini_empty_response_is_an_error(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path, gemini_api_key="gemini-test")
    llm = GeminiLLMProvider(settings)
    monkeypatch.setattr(
        llm,
        "_client",
        SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: SimpleNamespace(text=None))),
    )
    with pytest.raises(ProviderRequestError):
        llm.generate("system", "user")


def test_retry_call_retries_transient_errors(monkeypatch) -> None:
    attempts = {"count": 0}
    monkeypatch.setattr("app.llm.retry.time.sleep", lambda _: None)

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("temporary")
        return "ok"

    assert retry_call(
        "test",
        flaky,
        max_attempts=3,
        retryable=lambda exc: isinstance(exc, TimeoutError),
    ) == "ok"
    assert attempts["count"] == 3


def test_retry_call_does_not_retry_permanent_errors(monkeypatch) -> None:
    attempts = {"count": 0}
    monkeypatch.setattr("app.llm.retry.time.sleep", lambda _: None)

    def permanent() -> str:
        attempts["count"] += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        retry_call(
            "test",
            permanent,
            max_attempts=3,
            retryable=lambda exc: isinstance(exc, TimeoutError),
        )
    assert attempts["count"] == 1
