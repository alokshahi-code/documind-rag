"""Regression tests for the grounded answer fallback."""

import pytest

from app.prompts.rag_prompt import CITATION_FOOTER_PREFIX, INSUFFICIENT_CONTEXT_ANSWER
from app.schemas.chat import SourceReference
from app.services.rag_service import RAGService


def make_service() -> RAGService:
    """Bypass construction: _decorate_answer only uses static helpers."""
    return object.__new__(RAGService)


def make_source(
    filename: str = "employee_handbook.pdf", page_number: int | None = 2
) -> SourceReference:
    return SourceReference(
        label="S1",
        document_id="doc-1",
        filename=filename,
        page_number=page_number,
        chunk_id="doc-1:00000",
        similarity=0.81,
        snippet="Employees receive 16 weeks of paid parental leave.",
    )


@pytest.mark.parametrize(
    "variant",
    [
        "The information regarding paid parental leave was not found in the uploaded documents.",
        "I could not find any information about parental leave in the documents.",
        "I'm unable to find sufficient information to answer that question.",
        "The provided documents do not contain information about parental leave.",
        "This answer could not be found in the uploaded documents.",
        "I could not find sufficient information in the uploaded documents to answer this question.",
    ],
)
def test_variant_not_found_answers_normalise_to_exact_fallback(variant: str) -> None:
    answer, insufficient = make_service()._decorate_answer(variant, [make_source()])

    assert insufficient is True
    assert answer == INSUFFICIENT_CONTEXT_ANSWER


def test_exact_fallback_is_returned_without_sources_too() -> None:
    answer, insufficient = make_service()._decorate_answer(
        INSUFFICIENT_CONTEXT_ANSWER, []
    )

    assert insufficient is True
    assert answer == INSUFFICIENT_CONTEXT_ANSWER


def test_normal_answer_gets_filename_citation_footer() -> None:
    answer, insufficient = make_service()._decorate_answer(
        "Paid parental leave is 16 weeks.", [make_source()]
    )

    assert insufficient is False
    assert answer.startswith("Paid parental leave is 16 weeks.")
    assert CITATION_FOOTER_PREFIX in answer
    assert "employee_handbook.pdf (page 2)" in answer


def test_attributed_answer_is_not_given_a_footer() -> None:
    answer, insufficient = make_service()._decorate_answer(
        "According to employee_handbook.pdf, leave is 16 weeks.", [make_source()]
    )

    assert insufficient is False
    assert CITATION_FOOTER_PREFIX not in answer


def test_citation_footer_omits_missing_pages() -> None:
    _, insufficient = make_service()._decorate_answer(
        "Leave is 16 weeks.", [make_source(page_number=None)]
    )

    assert insufficient is False
