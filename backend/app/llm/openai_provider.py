"""OpenAI chat and embedding providers."""

from __future__ import annotations

from collections.abc import Iterator

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from app.config import Settings
from app.core.exceptions import EmbeddingError, ProviderRequestError
from app.llm.base import EmbeddingProvider, LLMProvider
from app.llm.retry import retry_call
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429, 500, 502, 503, 504}
    return False


class OpenAILLMProvider(LLMProvider):
    """OpenAI Chat Completions provider."""

    def __init__(self, settings: Settings, *, model: str | None = None) -> None:
        api_key = settings.api_key_for("openai")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not configured")
        self.name = "openai"
        self.model = model or settings.openai_llm_model
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_output_tokens
        self._json_max_tokens = settings.llm_json_max_output_tokens
        self._max_retries = settings.embedding_max_retries
        self._base_delay = settings.embedding_retry_base_delay_seconds
        self._client = OpenAI(
            api_key=api_key,
            timeout=settings.api_timeout_seconds,
            max_retries=0,
        )

    def _messages(self, system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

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
            kwargs: dict[str, object] = {}
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            return self._client.chat.completions.create(
                model=self.model,
                messages=self._messages(system_prompt, user_prompt),
                temperature=self._temperature if temperature is None else temperature,
                max_tokens=self._json_max_tokens if json_mode else self._max_tokens,
                **kwargs,
            )

        try:
            response = retry_call(
                "openai.chat.completions",
                _call,
                max_attempts=self._max_retries,
                base_delay_seconds=self._base_delay,
                retryable=_is_retryable,
            )
            content = response.choices[0].message.content if response.choices else None
            if not content or not content.strip():
                raise ValueError("OpenAI returned an empty completion")
            return content.strip()
        except Exception as exc:
            logger.exception("OpenAI completion failed", extra={"model": self.model})
            raise ProviderRequestError(
                "The OpenAI language model request failed. Check the server logs for details."
            ) from exc

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> Iterator[str]:
        def _open_stream():
            return self._client.chat.completions.create(
                model=self.model,
                messages=self._messages(system_prompt, user_prompt),
                temperature=self._temperature if temperature is None else temperature,
                max_tokens=self._max_tokens,
                stream=True,
            )

        try:
            stream = retry_call(
                "openai.chat.completions.stream",
                _open_stream,
                max_attempts=self._max_retries,
                base_delay_seconds=self._base_delay,
                retryable=_is_retryable,
            )
        except Exception as exc:
            logger.exception("OpenAI streaming request failed", extra={"model": self.model})
            raise ProviderRequestError("The OpenAI streaming request failed.") from exc

        try:
            for event in stream:
                if not event.choices:
                    continue
                delta = event.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as exc:
            logger.exception("OpenAI stream interrupted", extra={"model": self.model})
            raise ProviderRequestError("The OpenAI response stream was interrupted.") from exc


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embeddings provider with retry-aware batching."""

    def __init__(self, settings: Settings, *, model: str | None = None) -> None:
        api_key = settings.api_key_for("openai")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not configured")
        self.name = "openai"
        self.model = model or settings.openai_embedding_model
        self.signature = f"openai:{self.model}"
        self._max_retries = settings.embedding_max_retries
        self._base_delay = settings.embedding_retry_base_delay_seconds
        self._client = OpenAI(
            api_key=api_key,
            timeout=settings.api_timeout_seconds,
            max_retries=0,
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        def _call():
            return self._client.embeddings.create(
                model=self.model,
                input=texts,
                encoding_format="float",
            )

        try:
            response = retry_call(
                "openai.embeddings",
                _call,
                max_attempts=self._max_retries,
                base_delay_seconds=self._base_delay,
                retryable=_is_retryable,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors = [list(item.embedding) for item in ordered]
            if len(vectors) != len(texts):
                raise ValueError("Embedding count did not match input count")
            return vectors
        except Exception as exc:
            logger.exception("OpenAI embedding request failed", extra={"model": self.model})
            raise EmbeddingError(
                "The OpenAI embedding request failed. Check the server logs for details."
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed([text])
        return vectors[0]
