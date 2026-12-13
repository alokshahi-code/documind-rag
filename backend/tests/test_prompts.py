"""Prompt template tests."""

from __future__ import annotations

from app.prompts.rag_prompt import (
    INSUFFICIENT_CONTEXT_ANSWER,
    RAG_SYSTEM_PROMPT,
    build_history_block,
    build_rag_prompt,
)


def test_prompt_contains_strict_grounding_rules() -> None:
    prompt = build_rag_prompt(
        context="[S1] File: handbook.pdf, page 2\nRefunds take 5 days.",
        question="How long do refunds take?",
    )
    assert "Use only the supplied context" in prompt
    assert "Never fabricate facts" in prompt
    assert "If retrieved passages conflict" in prompt
    assert "handbook.pdf" in prompt
    assert "How long do refunds take?" in prompt
    assert prompt.endswith("Answer:")


def test_required_insufficient_answer_is_exact() -> None:
    assert (
        INSUFFICIENT_CONTEXT_ANSWER
        == "I could not find sufficient information in the uploaded documents to answer this question."
    )


def test_history_block_is_non_evidentiary_and_bounded() -> None:
    history = [
        {"role": "user", "content": "q" * 2000},
        {"role": "assistant", "content": "a"},
    ]
    block = build_history_block(history)
    assert "never use it as evidence" in block
    assert "User:" in block
    assert "Assistant:" in block
    assert len(block) < 1700
    assert build_history_block([]) == ""


def test_system_prompt_contains_required_placeholders() -> None:
    assert "{context}" in RAG_SYSTEM_PROMPT
    assert "{question}" in RAG_SYSTEM_PROMPT
