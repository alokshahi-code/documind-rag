"""Google Gemini chat and embedding providers using the google-genai SDK."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from google import genai
from google.genai import errors, types

from app.config import Settings
from app.core.exceptions import EmbeddingError, ProviderRequestError
from app.llm.base import EmbeddingProvider, LLMProvider
from app.llm.retry import retry_call
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _status_code(exc: Exception) -> int | None:
    for attribute in ("code", "status_code", "http_status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    return None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (errors.ServerError, TimeoutError)):
        return True
    code = _status_code(exc)
    return code in {408, 409, 429, 500, 502, 503, 504}


def _friendly_message(exc: Exception, *, model: str, kind: str) -> str | None:
    """Translate common Gemini API failures into actionable guidance."""
    code = _status_code(exc)
    if code == 404:
        return (
            f"The configured Gemini {kind} model '{model}' is not available for this "
            "API key. Update the model name in .env and restart the backend."
        )
    if code in {401, 403}:
        return "Gemini rejected the API key. Check GEMINI_API_KEY in .env."
    if code == 429:
        return "The Gemini rate limit was reached. Wait a moment and try again."
    return None


class GeminiLLMProvider(LLMProvider):
    """Gemini GenerateContent provider."""

    def __init__(self, settings: Settings, *, model: str | None = None) -> None:
        api_key = settings.api_key_for("gemini")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured")
        self.name = "gemini"
        self.model = model or settings.gemini_llm_model
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_output_tokens
        self._json_max_tokens = settings.llm_json_max_output_tokens
        self._max_retries = settings.embedding_max_retries
        self._base_delay = settings.embedding_retry_base_delay_seconds
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=settings.api_timeout_seconds * 1000),
        )

    def _config(
        self, system_prompt: str, temperature: float | None, *, json_mode: bool = False
    ) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._temperature if temperature is None else temperature,
            max_output_tokens=self._json_max_tokens if json_mode else self._max_tokens,
            response_mime_type="application/json" if json_mode else "text/plain",
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        try:
            text = response.text
        except (ValueError, AttributeError):
            text = None
        if not text:
            feedback = getattr(response, "prompt_feedback", None)
            raise ProviderRequestError(
                "Gemini returned an empty or blocked response"
                + (f" ({feedback})" if feedback else ".")
            )
        return str(text).strip()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> str:
        return self._complete(
            system_prompt, user_prompt, temperature=temperature, json_mode=False
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> str:
        return self._complete(
            system_prompt, user_prompt, temperature=temperature, json_mode=True
        )

    def _complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None,
        json_mode: bool,
    ) -> str:
        def _call():
            return self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=self._config(system_prompt, temperature, json_mode=json_mode),
            )

        try:
            response = retry_call(
                "gemini.generate_content",
                _call,
                max_attempts=self._max_retries,
                base_delay_seconds=self._base_delay,
                retryable=_is_retryable,
            )
            return self._extract_text(response)
        except ProviderRequestError:
            raise
        except Exception as exc:
            logger.exception("Gemini completion failed", extra={"model": self.model})
            raise ProviderRequestError(
                _friendly_message(exc, model=self.model, kind="language")
                or "The Gemini language model request failed. Check the server logs for details."
            ) from exc

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> Iterator[str]:
        def _open_stream():
            return self._client.models.generate_content_stream(
                model=self.model,
                contents=user_prompt,
                config=self._config(system_prompt, temperature),
            )

        try:
            stream = retry_call(
                "gemini.generate_content_stream",
                _open_stream,
                max_attempts=self._max_retries,
                base_delay_seconds=self._base_delay,
                retryable=_is_retryable,
            )
        except Exception as exc:
            logger.exception("Gemini streaming request failed", extra={"model": self.model})
            raise ProviderRequestError(
                _friendly_message(exc, model=self.model, kind="language")
                or "The Gemini streaming request failed."
            ) from exc

        try:
            for event in stream:
                try:
                    text = event.text
                except (ValueError, AttributeError):
                    text = None
                if text:
                    yield str(text)
        except Exception as exc:
            logger.exception("Gemini stream interrupted", extra={"model": self.model})
            raise ProviderRequestError(
                _friendly_message(exc, model=self.model, kind="language")
                or "The Gemini response stream was interrupted."
            ) from exc


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini embedding provider (document and query task types)."""

    def __init__(self, settings: Settings, *, model: str | None = None) -> None:
        api_key = settings.api_key_for("gemini")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured")
        self.name = "gemini"
        self.model = model or settings.gemini_embedding_model
        self._dimensions = settings.gemini_embedding_dimensions
        suffix = f":{self._dimensions}" if self._dimensions else ""
        self.signature = f"gemini:{self.model}{suffix}"
        self._max_retries = settings.embedding_max_retries
        self._base_delay = settings.embedding_retry_base_delay_seconds
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=settings.api_timeout_seconds * 1000),
        )

    def _config(self, task_type: str) -> types.EmbedContentConfig:
        kwargs: dict[str, Any] = {"task_type": task_type}
        if self._dimensions:
            kwargs["output_dimensionality"] = self._dimensions
        return types.EmbedContentConfig(**kwargs)

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        def _call():
            return self._client.models.embed_content(
                model=self.model,
                contents=texts,
                config=self._config(task_type),
            )

        try:
            response = retry_call(
                f"gemini.embed_content.{task_type.lower()}",
                _call,
                max_attempts=self._max_retries,
                base_delay_seconds=self._base_delay,
                retryable=_is_retryable,
            )
            embeddings = getattr(response, "embeddings", None) or []
            vectors = [list(embedding.values) for embedding in embeddings if embedding.values]
            if len(vectors) != len(texts):
                raise ValueError("Embedding count did not match input count")
            if any(not vector for vector in vectors):
                raise ValueError("Gemini returned an empty embedding")
            return vectors
        except Exception as exc:
            logger.exception("Gemini embedding request failed", extra={"model": self.model})
            raise EmbeddingError(
                _friendly_message(exc, model=self.model, kind="embedding")
                or "The Gemini embedding request failed. Check the server logs for details."
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]
