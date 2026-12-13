"""Provider interfaces shared by LLM and embedding backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator


class LLMProvider(ABC):
    """Interface for chat-completion providers."""

    name: str
    model: str

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> str:
        """Return a complete answer for the supplied prompts."""

    @abstractmethod
    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """Yield answer text incrementally."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> str:
        """Return a JSON document, using provider-side JSON mode when supported."""
        return self.generate(system_prompt, user_prompt, temperature=temperature)


class EmbeddingProvider(ABC):
    """Interface for document and query embedding providers."""

    name: str
    model: str
    signature: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
