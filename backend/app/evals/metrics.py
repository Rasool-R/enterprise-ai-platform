"""Deterministic IR, citation, coverage, and latency percentile metric functions."""

import math
from collections.abc import Sequence

from app.ingestion.normalizer import normalize_text


def compute_recall_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    *,
    k: int = 5,
) -> float:
    """Compute Recall@K over deduplicated top-K retrieved document identifiers."""
    expected = set(expected_doc_ids)
    if not expected:
        return 1.0

    dedup_top_k: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in dedup_top_k:
            dedup_top_k.append(doc_id)
        if len(dedup_top_k) >= k:
            break

    hits = sum(1 for doc_id in expected if doc_id in dedup_top_k)
    return round(hits / len(expected), 4)


def compute_reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant document, or 0.0)."""
    expected = set(expected_doc_ids)
    if not expected:
        return 1.0

    seen: set[str] = set()
    rank = 0
    for doc_id in retrieved_doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        if doc_id in expected:
            return round(1.0 / rank, 4)
    return 0.0


def compute_citation_correctness(
    cited_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
) -> float:
    """Compute fraction of emitted citations pointing to ground-truth relevant documents."""
    if not cited_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    valid_citations = sum(1 for doc_id in cited_doc_ids if doc_id in expected)
    return round(valid_citations / len(cited_doc_ids), 4)


def compute_term_coverage(answer: str, expected_terms: Sequence[str]) -> float:
    """Compute fraction of expected normalized factual terms present in the answer."""
    if not expected_terms:
        return 1.0
    normalized_answer = normalize_text(answer).lower()
    matched = sum(1 for term in expected_terms if normalize_text(term).lower() in normalized_answer)
    return round(matched / len(expected_terms), 4)


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Compute nearest-rank percentile (0-100) for a sequence of numeric latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    clamped = min(100.0, max(0.0, percentile))
    index = max(0, math.ceil((clamped / 100.0) * len(ordered)) - 1)
    return round(float(ordered[index]), 2)


def mean(values: Sequence[float]) -> float:
    """Return arithmetic mean rounded to 4 decimal places, or 0.0 when empty."""
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)
