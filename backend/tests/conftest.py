"""Shared pytest fixtures and deterministic fake AI providers."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile

from app.config import Settings
from app.core.exceptions import ProviderRequestError
from app.llm.base import EmbeddingProvider, LLMProvider
from app.main import create_app

TOKEN_RE = re.compile(r"[a-z0-9]+")


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic bag-of-words embeddings for offline testing."""

    def __init__(self) -> None:
        self.name = "gemini"
        self.model = "gemini-embedding-001"
        self.signature = "gemini:gemini-embedding-001"
        self.document_batches: list[int] = []

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 128
        for token in TOKEN_RE.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()  # noqa: S324 - test only
            vector[int(digest[:8], 16) % 128] += 1.0
        # Add a tiny full-text signal so even unrelated text has a stable vector.
        digest = hashlib.md5(text.encode("utf-8")).hexdigest()  # noqa: S324 - test only
        vector[int(digest[:8], 16) % 128] += 0.05
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(len(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLMProvider(LLMProvider):
    """Grounded-looking fake that never contacts an external API."""

    def __init__(self) -> None:
        self.name = "gemini"
        self.model = "fake-grounded-llm"
        self.calls = 0
        self.prompts: list[str] = []

    @staticmethod
    def _filename(system_prompt: str) -> str:
        match = re.search(r"File: ([^,\n]+)", system_prompt)
        return match.group(1).strip() if match else "the uploaded document"

    def generate(
        self, system_prompt: str, user_prompt: str, *, temperature: float | None = None
    ) -> str:
        self.calls += 1
        self.prompts.append(system_prompt)
        filename = self._filename(system_prompt)
        return (
            f"According to {filename}, the requested information is documented "
            f"in the retrieved passage [S1]."
        )

    def stream(
        self, system_prompt: str, user_prompt: str, *, temperature: float | None = None
    ) -> Iterator[str]:
        answer = self.generate(system_prompt, user_prompt, temperature=temperature)
        for token in answer.split(" "):
            yield token + " "


class NoCitationLLMProvider(FakeLLMProvider):
    """Returns an uncited answer to exercise automatic attribution."""

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float | None = None) -> str:
        self.calls += 1
        self.prompts.append(system_prompt)
        return "The refund window is 30 days."


class FailingLLMProvider(FakeLLMProvider):
    """Simulates a provider outage without contacting any API."""

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float | None = None) -> str:
        self.calls += 1
        raise ProviderRequestError("The AI provider request failed. Please try again.")

    def stream(
        self, system_prompt: str, user_prompt: str, *, temperature: float | None = None
    ) -> Iterator[str]:
        self.calls += 1
        raise ProviderRequestError("The AI provider request failed. Please try again.")
        yield ""  # pragma: no cover - keeps this a generator


def make_settings(tmp_path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "environment": "test",
        "sqlite_path": tmp_path / "app.db",
        "upload_directory": tmp_path / "uploads",
        "chroma_persist_directory": tmp_path / "chroma",
        "rate_limit_enabled": False,
        "llm_provider": "gemini",
        "embedding_provider": "gemini",
        "gemini_api_key": "test-gemini-key",
        "top_k": 3,
        "chunk_size": 300,
        "chunk_overlap": 60,
        "max_context_chars": 12000,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def fake_embedding() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def app(settings, fake_llm, fake_embedding):
    return create_app(
        settings,
        llm_factory=lambda _settings, _name: fake_llm,
        embedding_factory=lambda _settings, _name: fake_embedding,
    )


@pytest.fixture
def client(app) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def no_citation_client(tmp_path, fake_embedding):
    settings = make_settings(tmp_path)
    llm = NoCitationLLMProvider()
    app = create_app(
        settings,
        llm_factory=lambda _settings, _name: llm,
        embedding_factory=lambda _settings, _name: fake_embedding,
    )
    with TestClient(app) as test_client:
        yield test_client


def upload_file(
    filename: str,
    content: bytes,
    content_type: str = "text/plain",
) -> tuple[str, tuple[str, bytes, str]]:
    return ("files", (filename, content, content_type))


def upload_txt(
    client: TestClient,
    content: str = (
        "REFUND POLICY\n\nCustomers may request a full refund within 30 days of purchase. "
        "Refunds are processed within five business days.\n\n"
        "SHIPPING\n\nStandard shipping takes three to five business days."
    ),
    filename: str = "faq.txt",
):
    return client.post(
        "/documents/upload",
        files=[upload_file(filename, content.encode("utf-8"), "text/plain")],
    )


def docx_bytes(paragraphs: list[str]) -> bytes:
    """Build a minimal, valid DOCX package for upload and extraction tests."""
    import zipfile
    from xml.sax.saxutils import escape

    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        for text in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


def create_pdf(path, pages: list[str], password: str | None = None) -> None:
    """Create a real PDF fixture with PyMuPDF."""
    import pymupdf

    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    if password:
        document.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        document.save(str(path))
    document.close()


@pytest.fixture
def make_upload():
    """Return a Starlette UploadFile factory for utility-level tests."""

    def _make(
        data: bytes,
        filename: str = "sample.txt",
        content_type: str = "text/plain",
    ) -> UploadFile:
        return UploadFile(
            file=io.BytesIO(data),
            filename=filename,
            headers=Headers({"content-type": content_type}),
            size=len(data),
        )

    return _make
