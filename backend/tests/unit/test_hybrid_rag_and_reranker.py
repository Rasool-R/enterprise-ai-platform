"""Unit tests for bilingual text search, RRF fusion, rerankers, hybrid RAG, and ablation."""

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import httpx
import pytest
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.db.tenant import TenantContext
from app.evals.runner import (
    load_eval_dataset,
    render_ablation_markdown,
    run_retrieval_ablation,
)
from app.rag.fusion import fuse_reciprocal_rank
from app.rag.reranker import HttpReranker, LexicalCrossTermReranker, NoOpReranker
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from app.rag.text_search import (
    build_safe_or_tsquery,
    extract_informative_tokens,
    passes_keyword_relevance_guard,
)
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider

_ABLATION_DATASET = (
    Path(__file__).resolve().parents[3] / "evals" / "datasets" / "retrieval_ablation_v1.json"
)


class _NoopSession:
    def add(self, _entity: object) -> None:
        return None

    async def commit(self) -> None:
        return None


class _StaticDenseRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def retrieve(
        self,
        *,
        query_vector: Sequence[float],
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        top_k: int,
        min_score: float,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedChunk]:
        _ = (query_vector, embedding_model, embedding_version, embedding_dim, min_score)
        _ = document_ids
        return list(self._chunks[:top_k])


class _StaticKeywordRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def retrieve_keyword(
        self,
        *,
        query_text: str,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedChunk]:
        _ = (query_text, document_ids)
        return list(self._chunks[:top_k])


def _make_chunk(
    text: str,
    *,
    chunk_id: uuid.UUID | None = None,
    score: float = 0.7,
    section: str | None = None,
    idx: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=uuid.uuid4(),
        filename="sample.txt",
        chunk_id=chunk_id or uuid.uuid4(),
        chunk_index=idx,
        content=text,
        page_number=1,
        section_title=section,
        char_start=0,
        char_end=len(text),
        score=score,
    )


def test_bilingual_tsquery_sanitizes_operators_and_guards_single_word_noise() -> None:
    query = "قرارداد کد PRS-405! & (تمدید | 'injection':*) در سال ۱۴۰۵"
    tokens = extract_informative_tokens(query)
    assert "قرارداد" in tokens
    assert "prs" in tokens
    assert "405" in tokens
    assert "1405" in tokens

    tsquery = build_safe_or_tsquery(query)
    assert "'" not in tsquery
    assert ":" not in tsquery
    assert "&" not in tsquery
    assert " | " in tsquery

    # Single shared generic token on a long Persian question must fail the guard.
    passed, _ = passes_keyword_relevance_guard(
        "هزینه بیمه تکمیلی دندانپزشکی خانواده مدیران در سال آینده چقدر است؟",
        "تمدید قرارداد منوط به توافق کتبی مدیران طرفین است.",
    )
    assert passed is False

    # Genuine bilingual match passes.
    passed_ok, coverage = passes_keyword_relevance_guard(
        "تاریخ انقضای قرارداد پشتیبانی شرکت پارس چیست؟",
        "قرارداد پشتیبانی نرم‌افزاری شرکت پارس در تاریخ 1405/12/29 منقضی می‌شود.",
    )
    assert passed_ok is True
    assert coverage >= 0.4


def test_reciprocal_rank_fusion_promotes_consensus_chunks_and_normalizes_scores() -> None:
    c_dense_only = _make_chunk("Dense only hit", score=0.95, idx=0)
    c_shared = _make_chunk("Consensus hit in both retrievers", score=0.80, idx=1)
    c_kw_only = _make_chunk("Keyword only hit", score=0.90, idx=2)

    fused = fuse_reciprocal_rank(
        [
            [c_dense_only, c_shared],
            [c_kw_only, c_shared],
        ],
        k=60,
        top_k=3,
    )

    assert len(fused) == 3
    assert fused[0].chunk_id == c_shared.chunk_id
    assert all(0.0 < item.score <= 1.0 for item in fused)
    assert fused[0].score > fused[1].score


async def test_lexical_and_noop_rerankers_promote_exact_identifier_and_section() -> None:
    generic = _make_chunk(
        "Standard enterprise vendor contracts include annual renewal reviews.",
        score=0.88,
        section="General Terms",
        idx=0,
    )
    exact = _make_chunk(
        "Under contract CNT-9042-IR the annual fee is 62000 USD and expiry is 2027-04-30.",
        score=0.72,
        section="Reference CNT-9042-IR",
        idx=1,
    )

    noop = await NoOpReranker().rerank(
        query="CNT-9042-IR expiry",
        chunks=[generic, exact],
        top_n=2,
    )
    assert noop[0].chunk_id == generic.chunk_id

    reranked = await LexicalCrossTermReranker().rerank(
        query="CNT-9042-IR expiry",
        chunks=[generic, exact],
        top_n=2,
    )
    assert reranked[0].chunk_id == exact.chunk_id
    assert reranked[0].score > reranked[1].score


async def test_http_reranker_retries_and_maps_indices() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/v1/rerank"
        assert request.headers["Authorization"] == "Bearer rk-test"
        body = json.loads(request.content)
        assert body["model"] == "bge-reranker-v2-m3"
        if calls == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.96},
                    {"index": 0, "relevance_score": 0.41},
                ]
            },
        )

    reranker = HttpReranker(
        api_base_url="https://rerank.example.test/v1",
        api_key="rk-test",
        model_name="bge-reranker-v2-m3",
        backoff_base_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )

    c0 = _make_chunk("First chunk", idx=0)
    c1 = _make_chunk("Second chunk matching target", idx=1)
    ordered = await reranker.rerank(query="target", chunks=[c0, c1], top_n=2)

    assert calls == 2
    assert [item.chunk_id for item in ordered] == [c1.chunk_id, c0.chunk_id]
    assert ordered[0].score == pytest.approx(0.96)

    unconfigured = HttpReranker(api_base_url="", api_key="", model_name="bge-reranker-v2-m3")
    with pytest.raises(ServiceUnavailableError):
        await unconfigured.rerank(query="target", chunks=[c0], top_n=1)


async def test_rag_service_executes_hybrid_rrf_and_reranker(
    test_settings: Settings,
) -> None:
    shared = _make_chunk(
        "Contract CNT-9042-IR expires on 2027-04-30 with 62000 USD annual fee.",
        score=0.75,
        section="Reference CNT-9042-IR",
        idx=1,
    )
    distractor = _make_chunk(
        "Standard vendor contracts undergo periodic annual reviews.",
        score=0.85,
        section="Overview",
        idx=0,
    )

    service = RagService(
        session=cast(AsyncSession, _NoopSession()),
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            role=OrganizationRole.VIEWER,
        ),
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=FakeLLMProvider(response_text="Contract CNT-9042-IR expires 2027-04-30 [1]."),
        retriever=_StaticDenseRetriever([distractor, shared]),
        keyword_retriever=_StaticKeywordRetriever([shared]),
        reranker=LexicalCrossTermReranker(),
    )

    resp = await service.query(
        RagQueryRequest(
            query="CNT-9042-IR expiry date",
            top_k=2,
            retrieval_mode="hybrid",
            use_reranker=True,
        )
    )
    assert resp.grounded is True
    assert resp.retrieval_mode == "hybrid"
    assert resp.reranked is True
    assert resp.citations[0].chunk_id == shared.chunk_id


async def test_retrieval_ablation_compares_all_four_configs_honestly() -> None:
    dataset = load_eval_dataset(_ABLATION_DATASET)
    ablation = await run_retrieval_ablation(dataset)

    assert ablation.baseline_config == "dense_baseline"
    assert [row.config_name for row in ablation.results] == [
        "dense_baseline",
        "keyword_fts",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    ]
    by_name = {row.config_name: row for row in ablation.results}
    assert by_name["hybrid_rrf_rerank"].recall_at_5 >= by_name["dense_baseline"].recall_at_5
    assert by_name["hybrid_rrf_rerank"].mrr >= by_name["dense_baseline"].mrr
    assert by_name["hybrid_rrf_rerank"].unanswerable_refusal_rate == 1.0

    md = render_ablation_markdown(ablation)
    assert "hybrid_rrf_rerank" in md
    assert "Delta MRR" in md
