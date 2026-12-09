"""Grounded RAG orchestration with insufficient-evidence gating and citation verification."""

import time

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext
from app.ingestion.normalizer import detect_language, normalize_text
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_TOKEN,
    build_rag_messages,
    extract_cited_indices,
    insufficient_evidence_message,
)
from app.rag.retriever import ChunkRetriever, PgVectorDenseRetriever, RetrievedChunk
from app.rag.schemas import RagCitation, RagQueryRequest, RagQueryResponse, RagUsageSummary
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
    """Executes tenant-scoped dense retrieval, evidence gating, and cited generation."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        tenant: TenantContext,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        llm_provider: LLMProvider,
        retriever: ChunkRetriever | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._settings = settings
        self._embeddings = embedding_provider
        self._llm = llm_provider
        self._retriever = retriever or PgVectorDenseRetriever(session=session, tenant=tenant)
        self._metrics = metrics
        self._audit = AuditService(session=session, tenant=tenant)

    async def query(self, request: RagQueryRequest) -> RagQueryResponse:
        """Retrieve relevant chunks, enforce grounding, and return cited answer."""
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

        embed_result = await self._embeddings.embed_texts([normalized_query])
        query_vector = embed_result.vectors[0]

        retrieved = await self._retriever.retrieve(
            query_vector=query_vector,
            embedding_model=embed_result.model_name,
            embedding_version=embed_result.model_version,
            embedding_dim=embed_result.dimension,
            top_k=effective_top_k,
            min_score=effective_min_score,
            document_ids=request.document_ids,
        )

        if not retrieved:
            duration_seconds = time.perf_counter() - started
            latency_ms = round(duration_seconds * 1000.0, 2)
            usage = RagUsageSummary(
                embedding_tokens=embed_result.prompt_tokens,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=embed_result.prompt_tokens,
                estimated_cost_usd=embed_result.estimated_cost_usd,
            )
            if self._metrics is not None:
                self._metrics.record_rag_query(
                    grounded=False,
                    retrieved_count=0,
                    duration_seconds=duration_seconds,
                    embedding_model=embed_result.model_name,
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
                llm_model=None,
                embedding_model=embed_result.model_name,
                usage=usage,
                latency_ms=latency_ms,
            )
            return RagQueryResponse(
                answer=insufficient_evidence_message(query_lang),
                grounded=False,
                insufficient_evidence=True,
                citations=[],
                retrieved_chunks_count=0,
                model=None,
                embedding_model=embed_result.model_name,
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
        total_cost = round(
            embed_result.estimated_cost_usd + completion.usage.estimated_cost_usd,
            8,
        )
        usage = RagUsageSummary(
            embedding_tokens=embed_result.prompt_tokens,
            prompt_tokens=completion.usage.prompt_tokens,
            completion_tokens=completion.usage.completion_tokens,
            total_tokens=embed_result.prompt_tokens + completion.usage.total_tokens,
            estimated_cost_usd=total_cost,
        )
        if self._metrics is not None:
            self._metrics.record_rag_query(
                grounded=grounded,
                retrieved_count=len(retrieved),
                duration_seconds=duration_seconds,
                embedding_model=embed_result.model_name,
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
            llm_model=completion.model,
            embedding_model=embed_result.model_name,
            usage=usage,
            latency_ms=latency_ms,
        )

        return RagQueryResponse(
            answer=answer,
            grounded=grounded,
            insufficient_evidence=insufficient_evidence,
            citations=citations,
            retrieved_chunks_count=len(retrieved),
            model=completion.model,
            embedding_model=embed_result.model_name,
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
                "llm_model": llm_model,
                "embedding_model": embedding_model,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": usage.estimated_cost_usd,
                "latency_ms": latency_ms,
            },
        )
        await self._session.commit()
