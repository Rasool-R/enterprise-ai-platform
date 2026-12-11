"""Bilingual (English and Persian) tokenization and safe PostgreSQL tsquery helpers."""

import re

from app.ingestion.normalizer import normalize_text

_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06ff]+", re.UNICODE)

BILINGUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "many",
        "may",
        "must",
        "of",
        "on",
        "or",
        "per",
        "that",
        "the",
        "this",
        "to",
        "up",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "از",
        "است",
        "این",
        "آن",
        "با",
        "برای",
        "به",
        "تا",
        "چقدر",
        "چند",
        "چیست",
        "در",
        "را",
        "که",
        "کدام",
        "می",
        "و",
        "های",
        "شد",
        "شود",
    }
)

_MAX_QUERY_TOKENS = 24


def extract_informative_tokens(text: str) -> list[str]:
    """Normalize text and return deduplicated informative English and Persian tokens."""
    normalized = normalize_text(text).lower()
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in _TOKEN_RE.findall(normalized):
        if len(tok) <= 1 or tok in BILINGUAL_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        ordered.append(tok)
        if len(ordered) >= _MAX_QUERY_TOKENS:
            break
    return ordered


def build_safe_or_tsquery(query: str) -> str:
    """Build an injection-safe PostgreSQL OR tsquery string from informative tokens."""
    tokens = extract_informative_tokens(query)
    if not tokens:
        return ""
    return " | ".join(tokens)


def keyword_overlap_stats(query: str, text: str) -> tuple[int, int, float]:
    """Return (matched_token_count, query_token_count, coverage_ratio) for a candidate chunk."""
    query_tokens = extract_informative_tokens(query)
    if not query_tokens:
        return 0, 0, 0.0
    text_tokens = set(extract_informative_tokens(text))
    matched = sum(1 for tok in query_tokens if tok in text_tokens)
    coverage = matched / len(query_tokens)
    return matched, len(query_tokens), coverage


def passes_keyword_relevance_guard(
    query: str,
    text: str,
    *,
    min_coverage: float = 0.20,
) -> tuple[bool, float]:
    """Filter out accidental single-word keyword hits on long queries."""
    matched, total, coverage = keyword_overlap_stats(query, text)
    if total == 0 or matched == 0:
        return False, 0.0
    if total <= 2:
        return True, coverage
    if matched >= 2 and coverage >= min_coverage:
        return True, coverage
    return False, coverage
