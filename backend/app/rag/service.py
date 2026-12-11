"""Grounded RAG orchestration with dense/keyword/hybrid RRF retrieval and reranking."""

import time

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext
from app.ingestion.normalizer import detect_language, normalize_text
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.rag.fusion import fuse_reciprocal_rank
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_TOKEN,
    build_rag_messages,
    extract_cited_indices,
    insufficient_evidence_message,
)
from app.rag.reranker import ChunkReranker
from app.rag.retriever import (
    ChunkRetriever,
    KeywordRetriever,
    PgVectorDenseRetriever,
    PgVectorKeywordRetriever,
    RetrievedChunk,
)
from app.rag.schemas import (
    RagCitation,
    RagQueryRequest,
    RagQueryResponse,
    RagUsageSummary,
    RetrievalMode,
)
from app.tenants.audit import AuditService

_MAX_EXCERPT_CHARS = 240


def _build_excerpt(text: str) -> str:
    if len(text) <= _MAX_EXCERPT_CHARS:
        return text
    return f"{text[: _MAX_EXCERPT_CHARS - 3].rstrip()}..."


def _to_citation(citation_index: int, chunk: RetrievedChunk) -> RagCitation:
    return RagCitation(
        citation_index=citation_index,
        document_id=chunk.document_id,
        filename=chunk.filename,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        section_title=chunk.section_title,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        score=chunk.score,
        excerpt=_build_excerpt(chunk.content),
    )


class RagService:
    """Executes tenant-scoped dense, keyword, or hybrid RRF retrieval with reranking and gating."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        tenant: TenantContext,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        llm_provider: LLMProvider,
        retriever: ChunkRetriever | None = None,
        keyword_retriever: KeywordRetriever | None = None,
        reranker: ChunkReranker | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._settings = settings
        self._embeddings = embedding_provider
        self._llm = llm_provider
        if retriever is None and keyword_retriever is None:
            self._retriever: ChunkRetriever = PgVectorDenseRetriever(
                session=session,
                tenant=tenant,
            )
            self._keyword_retriever: KeywordRetriever | None = PgVectorKeywordRetriever(
                session=session,
                tenant=tenant,
            )
        else:
            self._retriever = retriever or PgVectorDenseRetriever(session=session, tenant=tenant)
            self._keyword_retriever = keyword_retriever
        self._reranker = reranker
        self._metrics = metrics
        self._audit = AuditService(session=session, tenant=tenant)

    def _resolve_retrieval_mode(self, requested: RetrievalMode | None) -> RetrievalMode:
        mode: RetrievalMode = requested or self._settings.rag_retrieval_mode
        if mode in {"hybrid", "keyword"} and self._keyword_retriever is None:
            return "dense"
        return mode

    async def query(self, request: RagQueryRequest) -> RagQueryResponse:
        """Retrieve relevant chunks, optionally rerank, enforce grounding, and cite sources."""
        started = time.perf_counter()
        normalized_query = normalize_text(request.query)
        query_lang = detect_language(normalized_query)

        effective_top_k = min(
            request.top_k if request.top_k is not None else self._settings.rag_default_top_k,
            self._settings.rag_max_top_k,
        )
        effective_min_score = (
            request.min_score
            if request.min_score is not None
            else self._settings.rag_min_similarity_score
        )
        effective_mode = self._resolve_retrieval_mode(request.retrieval_mode)
        should_rerank = self._reranker is not None and (
            request.use_reranker if request.use_reranker is not None else True
        )

        # Fetch a wider candidate pool when fusing or reranking, bounded by rag_max_top_k.
        needs_pool = effective_mode == "hybrid" or should_rerank
        candidate_k = (
            min(effective_top_k * 2, self._settings.rag_max_top_k)
            if needs_pool
            else effective_top_k
        )

        embedding_tokens = 0
        embedding_cost = 0.0
        embedding_model = self._embeddings.model_name

        dense_hits: list[RetrievedChunk] = []
        keyword_hits: list[RetrievedChunk] = []

        if effective_mode in {"dense", "hybrid"}:
            embed_result = await self._embeddings.embed_texts([normalized_query])
            embedding_tokens = embed_result.prompt_tokens
            embedding_cost = embed_result.estimated_cost_usd
            embedding_model = embed_result.model_name
            dense_hits = await self._retriever.retrieve(
                query_vector=embed_result.vectors[0],
                embedding_model=embed_result.model_name,
                embedding_version=embed_result.model_version,
                embedding_dim=embed_result.dimension,
                top_k=candidate_k,
                min_score=effective_min_score,
                document_ids=request.document_ids,
            )

        if effective_mode in {"keyword", "hybrid"} and self._keyword_retriever is not None:
            keyword_hits = await self._keyword_retriever.retrieve_keyword(
                query_text=normalized_query,
                top_k=candidate_k,
                document_ids=request.document_ids,
            )

        if effective_mode == "hybrid":
            candidates = fuse_reciprocal_rank(
                [dense_hits, keyword_hits],
                k=self._settings.rag_rrf_k,
                top_k=candidate_k if should_rerank else effective_top_k,
            )
        elif effective_mode == "keyword":
            candidates = keyword_hits[: candidate_k if should_rerank else effective_top_k]
        else:
            candidates = dense_hits[: candidate_k if should_rerank else effective_top_k]

        reranked = False
        if should_rerank and self._reranker is not None and candidates:
            retrieved = await self._reranker.rerank(
                query=normalized_query,
                chunks=candidates,
                top_n=effective_top_k,
            )
            reranked = True
        else:
            retrieved = candidates[:effective_top_k]

        if not retrieved:
            duration_seconds = time.perf_counter() - started
            latency_ms = round(duration_seconds * 1000.0, 2)
            usage = RagUsageSummary(
                embedding_tokens=embedding_tokens,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=embedding_tokens,
                estimated_cost_usd=embedding_cost,
            )
            if self._metrics is not None:
                self._metrics.record_rag_query(
                    grounded=False,
                    retrieved_count=0,
                    duration_seconds=duration_seconds,
                    embedding_model=embedding_model,
                    llm_model=None,
                    embedding_tokens=usage.embedding_tokens,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=usage.estimated_cost_usd,
                )
            await self._record_audit(
                retrieved_count=0,
                cited_count=0,
                grounded=False,
                insufficient_evidence=True,
                retrieval_mode=effective_mode,
                reranked=reranked,
                llm_model=None,
                embedding_model=embedding_model,
                usage=usage,
                latency_ms=latency_ms,
            )
            return RagQueryResponse(
                answer=insufficient_evidence_message(query_lang),
                grounded=False,
                insufficient_evidence=True,
                citations=[],
                retrieved_chunks_count=0,
                retrieval_mode=effective_mode,
                reranked=reranked,
                model=None,
                embedding_model=embedding_model,
                usage=usage,
                latency_ms=latency_ms,
            )

        messages = build_rag_messages(query=normalized_query, chunks=retrieved)
        completion = await self._llm.complete(messages)

        raw_answer = completion.content.strip()
        flagged_insufficient = raw_answer.upper().startswith(INSUFFICIENT_EVIDENCE_TOKEN)
        cited_indices = (
            []
            if flagged_insufficient
            else extract_cited_indices(raw_answer, max_index=len(retrieved))
        )

        if flagged_insufficient:
            explanation = raw_answer[len(INSUFFICIENT_EVIDENCE_TOKEN) :].lstrip(" :-\n")
            answer = explanation or insufficient_evidence_message(query_lang)
            grounded = False
            insufficient_evidence = True
            citations: list[RagCitation] = []
        elif not cited_indices:
            answer = insufficient_evidence_message(query_lang)
            grounded = False
            insufficient_evidence = True
            citations = []
        else:
            answer = raw_answer
            grounded = True
            insufficient_evidence = False
            citations = [_to_citation(idx, retrieved[idx - 1]) for idx in cited_indices]

        duration_seconds = time.perf_counter() - started
        latency_ms = round(duration_seconds * 1000.0, 2)
        total_cost = round(embedding_cost + completion.usage.estimated_cost_usd, 8)
        usage = RagUsageSummary(
            embedding_tokens=embedding_tokens,
            prompt_tokens=completion.usage.prompt_tokens,
            completion_tokens=completion.usage.completion_tokens,
            total_tokens=embedding_tokens + completion.usage.total_tokens,
            estimated_cost_usd=total_cost,
        )
        if self._metrics is not None:
            self._metrics.record_rag_query(
                grounded=grounded,
                retrieved_count=len(retrieved),
                duration_seconds=duration_seconds,
                embedding_model=embedding_model,
                llm_model=completion.model,
                embedding_tokens=usage.embedding_tokens,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                estimated_cost_usd=usage.estimated_cost_usd,
            )
        await self._record_audit(
            retrieved_count=len(retrieved),
            cited_count=len(citations),
            grounded=grounded,
            insufficient_evidence=insufficient_evidence,
            retrieval_mode=effective_mode,
            reranked=reranked,
            llm_model=completion.model,
            embedding_model=embedding_model,
            usage=usage,
            latency_ms=latency_ms,
        )

        return RagQueryResponse(
            answer=answer,
            grounded=grounded,
            insufficient_evidence=insufficient_evidence,
            citations=citations,
            retrieved_chunks_count=len(retrieved),
            retrieval_mode=effective_mode,
            reranked=reranked,
            model=completion.model,
            embedding_model=embedding_model,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def _record_audit(
        self,
        *,
        retrieved_count: int,
        cited_count: int,
        grounded: bool,
        insufficient_evidence: bool,
        retrieval_mode: RetrievalMode,
        reranked: bool,
        llm_model: str | None,
        embedding_model: str,
        usage: RagUsageSummary,
        latency_ms: float,
    ) -> None:
        self._audit.record(
            action="rag.query_executed",
            resource_type="rag_query",
            details={
                "retrieved_chunks_count": retrieved_count,
                "cited_chunks_count": cited_count,
                "grounded": grounded,
                "insufficient_evidence": insufficient_evidence,
                "retrieval_mode": retrieval_mode,
                "reranked": reranked,
                "llm_model": llm_model,
                "embedding_model": embedding_model,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": usage.estimated_cost_usd,
                "latency_ms": latency_ms,
            },
        )
        await self._session.commit()
