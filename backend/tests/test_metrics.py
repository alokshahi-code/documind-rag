"""Unit tests for dependency-free evaluation metrics."""

from __future__ import annotations

from app.utils import metrics


def test_token_f1_prefers_exact_overlap():
    assert metrics.token_f1("refund within 30 days", "refund within 30 days") == 1.0
    assert metrics.token_f1("refund within 30 days", "shipping takes five business weeks") == 0.0


def test_keyword_recall_handles_phrases_and_token_fallback():
    assert metrics.keyword_recall("A refund takes five business days.", ["five business days"]) == 1.0
    assert metrics.keyword_recall("Refund window is 30 days.", ["30 days"]) == 1.0
    assert metrics.keyword_recall("Nothing relevant.", ["five business days"]) == 0.0


def test_grounding_score_counts_source_supported_tokens():
    score = metrics.grounding_score(
        "Refunds are processed within five business days.",
        ["Customers may request a refund. Refunds are processed within five business days."],
    )
    assert score > 0.8
    assert metrics.grounding_score("unrelated words", []) == 0.0


def test_retrieval_hit_and_aggregate():
    assert metrics.retrieval_hit(["doc-1"], ["doc-1"]) == 1.0
    assert metrics.retrieval_hit(["doc-2"], ["doc-1"]) == 0.0
    aggregate = metrics.aggregate(
        [
            {
                "retrieval_hit": 1.0,
                "citation_present": 1.0,
                "keyword_recall": 1.0,
                "answer_f1": 0.5,
                "grounding_score": 0.75,
                "insufficient_context": 0.0,
                "latency_ms": 10.0,
            },
            {
                "retrieval_hit": 0.0,
                "citation_present": 1.0,
                "keyword_recall": None,
                "answer_f1": None,
                "grounding_score": 0.5,
                "insufficient_context": 1.0,
                "latency_ms": 30.0,
            },
        ]
    )
    assert aggregate["case_count"] == 2
    assert aggregate["retrieval_hit_rate"] == 0.5
    assert aggregate["keyword_recall"] == 1.0
    assert aggregate["answer_f1"] == 0.5
    assert aggregate["avg_latency_ms"] == 20.0
