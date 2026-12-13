"""Deterministic, dependency-free metrics for the RAG evaluation dashboard."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "no", "not", "of", "on", "or", "our", "she", "so", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "you", "your", "can", "could", "should", "would", "may", "might", "must", "do",
    "does", "did", "also", "than", "only", "more", "most", "very", "any", "all",
}


def tokenize(text: str, *, min_length: int = 2) -> list[str]:
    """Lowercase alphanumeric tokens with common stopwords removed."""
    return [
        token
        for token in TOKEN_RE.findall((text or "").lower())
        if len(token) >= min_length and token not in STOPWORDS
    ]


def token_f1(prediction: str, reference: str) -> float:
    """Multiset token F1 between an answer and a reference answer."""
    predicted = Counter(tokenize(prediction))
    expected = Counter(tokenize(reference))
    if not predicted or not expected:
        return 0.0
    overlap = sum((predicted & expected).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def keyword_recall(answer: str, keywords: Iterable[str]) -> float | None:
    """Fraction of expected keywords or phrases present in the answer."""
    expected = [str(item).strip() for item in keywords if str(item).strip()]
    if not expected:
        return None
    lowered = " ".join((answer or "").lower().split())
    hits = 0
    for keyword in expected:
        normalized = " ".join(keyword.lower().split())
        if normalized in lowered:
            hits += 1
        else:
            tokens = tokenize(keyword)
            if tokens and all(token in lowered for token in tokens):
                hits += 1
    return round(hits / len(expected), 4)


def grounding_score(answer: str, source_texts: Iterable[str]) -> float:
    """Lexical support score: share of answer content tokens found in sources.

    This is an explicit lexical proxy for faithfulness, not an LLM judgement.
    """
    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0
    support = set(tokenize(" \n ".join(source_texts)))
    if not support:
        return 0.0
    covered = sum(1 for token in answer_tokens if token in support)
    return round(min(1.0, covered / len(answer_tokens)), 4)


def retrieval_hit(
    source_document_ids: Iterable[str], expected_document_ids: Iterable[str]
) -> float:
    """1.0 when retrieval found an expected document (or any document if unspecified)."""
    found = {str(item) for item in source_document_ids if item}
    expected = {str(item) for item in expected_document_ids if item}
    if expected:
        return 1.0 if found & expected else 0.0
    return 1.0 if found else 0.0


def citation_rate(has_sources: bool) -> float:
    return 1.0 if has_sources else 0.0


def aggregate(case_metrics: list[dict[str, float | None]]) -> dict[str, float | None]:
    """Average per-case metrics, ignoring undefined values."""
    if not case_metrics:
        return {
            "case_count": 0,
            "retrieval_hit_rate": 0.0,
            "citation_rate": 0.0,
            "keyword_recall": None,
            "answer_f1": None,
            "grounding_score": 0.0,
            "insufficient_context_rate": 0.0,
            "avg_latency_ms": 0.0,
        }

    def mean(key: str) -> float | None:
        values = [
            float(metric[key])
            for metric in case_metrics
            if metric.get(key) is not None
        ]
        return round(sum(values) / len(values), 4) if values else None

    return {
        "case_count": len(case_metrics),
        "retrieval_hit_rate": mean("retrieval_hit"),
        "citation_rate": mean("citation_present"),
        "keyword_recall": mean("keyword_recall"),
        "answer_f1": mean("answer_f1"),
        "grounding_score": mean("grounding_score"),
        "insufficient_context_rate": mean("insufficient_context"),
        "avg_latency_ms": mean("latency_ms"),
    }
