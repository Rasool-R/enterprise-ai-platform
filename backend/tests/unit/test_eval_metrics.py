"""Unit tests for IR, citation correctness, term coverage, and percentile helpers."""

from app.evals.metrics import (
    compute_citation_correctness,
    compute_percentile,
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_term_coverage,
)


def test_recall_at_k_deduplicates_documents_and_caps_at_k() -> None:
    retrieved = ["doc1", "doc1", "doc2", "doc3", "doc4", "doc5", "doc6"]
    assert compute_recall_at_k(retrieved, ["doc1", "doc5"], k=5) == 1.0
    assert compute_recall_at_k(retrieved, ["doc1", "doc6"], k=5) == 0.5
    assert compute_recall_at_k([], ["doc1"], k=5) == 0.0


def test_reciprocal_rank_uses_unique_document_positions() -> None:
    assert compute_reciprocal_rank(["docA", "docB", "docC"], ["docB"]) == 0.5
    assert compute_reciprocal_rank(["docA", "docA", "docB"], ["docB"]) == 0.5
    assert compute_reciprocal_rank(["docA", "docB"], ["docZ"]) == 0.0


def test_citation_correctness_and_bilingual_term_coverage() -> None:
    assert compute_citation_correctness(["doc1", "doc2"], ["doc1", "doc2"]) == 1.0
    assert compute_citation_correctness(["doc1", "doc_wrong"], ["doc1"]) == 0.5
    assert compute_citation_correctness([], ["doc1"]) == 0.0

    fa_answer = "حداقل طول رمز عبور 12 کاراکتر است و پس از 5 تلاش قفل می‌شود."
    assert compute_term_coverage(fa_answer, ["۱۲", "۵", "رمز عبور"]) == 1.0
    assert compute_term_coverage(fa_answer, ["۱۲", "ناپیدا"]) == 0.5


def test_compute_percentile_handles_empty_and_p95() -> None:
    assert compute_percentile([], 95.0) == 0.0
    latencies = [float(i) for i in range(1, 21)]
    assert compute_percentile(latencies, 95.0) == 19.0
    assert compute_percentile(latencies, 50.0) == 10.0
