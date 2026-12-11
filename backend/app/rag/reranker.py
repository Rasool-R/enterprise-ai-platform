"""Pluggable reranker interface with zero-cost bilingual lexical and HTTP implementations."""

import asyncio
import math
from collections.abc import Sequence
from typing import Protocol

import httpx
import structlog

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.ingestion.normalizer import normalize_text
from app.rag.retriever import RetrievedChunk
from app.rag.text_search import extract_informative_tokens

logger = structlog.get_logger("app.rag.reranker")

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


class ChunkReranker(Protocol):
    """Interface implemented by local or hosted cross-encoder rerankers."""

    @property
    def model_name(self) -> str: ...

    async def rerank(
        self,
        *,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        """Re-score and order candidate chunks by query relevance, returning up to top_n."""
        ...


class NoOpReranker:
    """Passthrough reranker preserving the incoming retrieval ranking."""

    @property
    def model_name(self) -> str:
        return "none"

    async def rerank(
        self,
        *,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        _ = query
        return list(chunks[:top_n])


class LexicalCrossTermReranker:
    """Fast CPU-only bilingual reranker blending IDF-weighted term overlap, phrase, and section."""

    def __init__(self, *, lexical_weight: float = 0.55) -> None:
        if not 0.0 <= lexical_weight <= 1.0:
            raise ValueError("lexical_weight must be between 0.0 and 1.0.")
        self._lexical_weight = lexical_weight

    @property
    def model_name(self) -> str:
        return "lexical-cross-term-v1"

    async def rerank(
        self,
        *,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_n <= 0:
            return []

        query_tokens = extract_informative_tokens(query)
        if not query_tokens:
            return list(chunks[:top_n])

        norm_query = normalize_text(query).lower()
        chunk_token_sets = [set(extract_informative_tokens(c.content)) for c in chunks]
        total_docs = len(chunks)

        # Compute candidate-pool IDF so rare exact identifiers and domain terms carry higher weight.
        idf: dict[str, float] = {}
        for tok in query_tokens:
            df = sum(1 for tok_set in chunk_token_sets if tok in tok_set)
            idf[tok] = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
        total_idf = sum(idf.values()) or 1.0

        bigrams = [
            f"{query_tokens[idx]} {query_tokens[idx + 1]}" for idx in range(len(query_tokens) - 1)
        ]

        rescored: list[RetrievedChunk] = []
        for chunk, tok_set in zip(chunks, chunk_token_sets, strict=True):
            matched_idf = sum(idf[tok] for tok in query_tokens if tok in tok_set)
            idf_coverage = matched_idf / total_idf

            norm_content = normalize_text(chunk.content).lower()
            phrase_bonus = 0.0
            if len(norm_query) >= 4 and norm_query in norm_content:
                phrase_bonus = 0.25
            elif bigrams:
                bigram_hits = sum(1 for bg in bigrams if bg in norm_content)
                phrase_bonus = 0.15 * (bigram_hits / len(bigrams))

            section_bonus = 0.0
            if chunk.section_title:
                section_tokens = set(extract_informative_tokens(chunk.section_title))
                if any(tok in section_tokens for tok in query_tokens):
                    section_bonus = 0.10

            lexical_score = min(1.0, idf_coverage + phrase_bonus + section_bonus)
            blended = round(
                (1.0 - self._lexical_weight) * chunk.score + self._lexical_weight * lexical_score,
                6,
            )
            rescored.append(
                RetrievedChunk(
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    score=blended,
                )
            )

        rescored.sort(key=lambda item: (-item.score, item.chunk_index))
        return rescored[:top_n]


class HttpReranker:
    """HTTP cross-encoder reranker compatible with Cohere, Jina, vLLM, and TEI /rerank APIs."""

    def __init__(
        self,
        *,
        api_base_url: str,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_base_url = api_base_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model_name

    async def rerank(
        self,
        *,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_n <= 0:
            return []

        if not self._api_base_url:
            raise ServiceUnavailableError(
                "HTTP reranker base URL is not configured (set RAG_RERANKER_API_BASE_URL)."
            )

        url = f"{self._api_base_url}/rerank"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, object] = {
            "model": self._model_name,
            "query": query,
            "documents": [chunk.content for chunk in chunks],
            "top_n": min(top_n, len(chunks)),
        }

        async with httpx.AsyncClient(
            timeout=self._timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    if attempt < self._max_retries:
                        await asyncio.sleep(self._backoff_base_seconds * (2**attempt))
                        continue
                    logger.warning("reranker_transport_failed", error_type=type(exc).__name__)
                    raise ServiceUnavailableError("Reranker service request failed.") from exc

                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                    await asyncio.sleep(self._backoff_base_seconds * (2**attempt))
                    continue

                if response.status_code >= 400:
                    logger.warning("reranker_http_error", status_code=response.status_code)
                    raise ServiceUnavailableError(
                        f"Reranker service returned HTTP {response.status_code}."
                    )

                return self._parse_response(response.json(), chunks=chunks, top_n=top_n)

        raise ServiceUnavailableError("Reranker request failed after retries.")

    @staticmethod
    def _parse_response(
        body: object,
        *,
        chunks: Sequence[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise ServiceUnavailableError("Reranker returned malformed response payload.")

        reranked: list[RetrievedChunk] = []
        seen_indices: set[int] = set()
        for item in body["results"]:
            if not isinstance(item, dict):
                continue
            raw_idx = item.get("index")
            raw_score = item.get("relevance_score", item.get("score"))
            if not isinstance(raw_idx, int) or not isinstance(raw_score, int | float):
                continue
            if not (0 <= raw_idx < len(chunks)) or raw_idx in seen_indices:
                continue
            seen_indices.add(raw_idx)
            base = chunks[raw_idx]
            reranked.append(
                RetrievedChunk(
                    document_id=base.document_id,
                    filename=base.filename,
                    chunk_id=base.chunk_id,
                    chunk_index=base.chunk_index,
                    content=base.content,
                    page_number=base.page_number,
                    section_title=base.section_title,
                    char_start=base.char_start,
                    char_end=base.char_end,
                    score=round(float(raw_score), 6),
                )
            )

        reranked.sort(key=lambda item: (-item.score, item.chunk_index))
        return reranked[:top_n]


def build_reranker(settings: Settings) -> ChunkReranker | None:
    """Instantiate the configured reranker backend from validated application settings."""
    if settings.rag_reranker_provider == "none":
        return None
    if settings.rag_reranker_provider == "lexical":
        return LexicalCrossTermReranker()
    return HttpReranker(
        api_base_url=settings.rag_reranker_api_base_url,
        api_key=settings.rag_reranker_api_key,
        model_name=settings.rag_reranker_model,
        timeout_seconds=settings.rag_reranker_timeout_seconds,
    )
