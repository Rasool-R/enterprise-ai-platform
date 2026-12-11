"""Tenant-scoped orchestration service for contract analysis and proposal comparison."""

import time
import uuid
from datetime import UTC, datetime

from fastapi import status
from sqlalchemy.ext.asyncio import AsyncSession

from app.analysis.contracts import extract_contract_with_optional_llm_fallback
from app.analysis.proposals import PROPOSAL_COMPARISON_PROMPT_ID, evaluate_proposal_criterion
from app.analysis.schemas import (
    AnalysisUsageSummary,
    ContractExpiryAnalysisRequest,
    ContractExpiryAnalysisResponse,
    ContractExpiryRecord,
    CriterionComparisonRow,
    ProposalComparisonRequest,
    ProposalComparisonResponse,
    ProposalCriterionAssessment,
    ProposalDocumentComparison,
)
from app.core.config import Settings
from app.core.exceptions import AppError, NotFoundError
from app.db.tenant import TenantContext
from app.ingestion.models import Document, DocumentStatus
from app.ingestion.normalizer import normalize_text
from app.ingestion.repository import DocumentChunkRepository, DocumentRepository
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.prompts.registry import get_prompt
from app.rag.fusion import fuse_reciprocal_rank
from app.rag.memory import estimate_tokens, select_chunks_within_budget
from app.rag.reranker import ChunkReranker
from app.rag.retriever import (
    ChunkRetriever,
    KeywordRetriever,
    PgVectorDenseRetriever,
    PgVectorKeywordRetriever,
    RetrievedChunk,
)
from app.rag.schemas import RetrievalMode
from app.tenants.audit import AuditService

_STATUS_SORT_ORDER: dict[str, int] = {
    "expiring_within_window": 0,
    "expired": 1,
    "active_outside_window": 2,
    "undetermined": 3,
}


class DocumentAnalysisService:
    """Executes tenant-scoped contract expiry analysis and cross-document proposal comparison."""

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
        self._doc_repo = DocumentRepository(session=session, tenant=tenant)
        self._chunk_repo = DocumentChunkRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    def _resolve_retrieval_mode(self, requested: RetrievalMode | None) -> RetrievalMode:
        mode: RetrievalMode = requested or self._settings.rag_retrieval_mode
        if mode in {"hybrid", "keyword"} and self._keyword_retriever is None:
            return "dense"
        return mode

    async def _load_ready_documents(
        self,
        document_ids: list[uuid.UUID] | None,
        *,
        require_explicit_ready: bool,
    ) -> list[Document]:
        if document_ids is None:
            return await self._doc_repo.list_documents(
                limit=50,
                status_filter=DocumentStatus.READY,
            )

        deduped_ids: list[uuid.UUID] = []
        seen: set[uuid.UUID] = set()
        for doc_id in document_ids:
            if doc_id not in seen:
                seen.add(doc_id)
                deduped_ids.append(doc_id)

        documents: list[Document] = []
        for doc_id in deduped_ids:
            doc = await self._doc_repo.get_by_id(doc_id)
            if doc is None:
                raise NotFoundError(f"Document '{doc_id}' was not found.")
            if require_explicit_ready and doc.status != DocumentStatus.READY.value:
                raise AppError(
                    f"Document '{doc.filename}' must be ingested (ready) before analysis.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="document_not_ready",
                )
            documents.append(doc)
        return documents

    async def analyze_expiring_contracts(
        self,
        request: ContractExpiryAnalysisRequest,
    ) -> ContractExpiryAnalysisResponse:
        """Scan tenant documents for expiring contracts using deterministic parsing first."""
        started = time.perf_counter()
        ref_date = request.reference_date or datetime.now(tz=UTC).date()
        documents = await self._load_ready_documents(
            request.document_ids,
            require_explicit_ready=request.document_ids is not None,
        )

        all_records: list[ContractExpiryRecord] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        total_cost = 0.0
        prompt_id: str | None = None
        prompt_version: str | None = None

        for doc in documents:
            chunks = await self._chunk_repo.list_for_document(doc.id, limit=500)
            record, fallback_usage = await extract_contract_with_optional_llm_fallback(
                doc,
                chunks,
                reference_date=ref_date,
                window_days=request.window_days,
                llm_provider=self._llm,
                use_llm_fallback=request.use_llm_fallback,
                explicitly_selected=request.document_ids is not None,
            )
            all_records.append(record)
            prompt_tokens += fallback_usage.prompt_tokens
            completion_tokens += fallback_usage.completion_tokens
            total_tokens += fallback_usage.total_tokens
            total_cost = round(total_cost + fallback_usage.estimated_cost_usd, 8)
            if fallback_usage.prompt_id is not None:
                prompt_id = fallback_usage.prompt_id
                prompt_version = fallback_usage.prompt_version

        expiring_count = sum(1 for r in all_records if r.status == "expiring_within_window")
        expired_count = sum(1 for r in all_records if r.status == "expired")
        active_outside_count = sum(1 for r in all_records if r.status == "active_outside_window")
        undetermined_count = sum(1 for r in all_records if r.status == "undetermined")

        visible = (
            all_records
            if request.include_non_expiring
            else [r for r in all_records if r.status in {"expiring_within_window", "expired"}]
        )
        visible.sort(
            key=lambda r: (
                _STATUS_SORT_ORDER[r.status],
                r.days_until_expiry if r.days_until_expiry is not None else 10**9,
                r.filename,
            )
        )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        usage = AnalysisUsageSummary(
            embedding_tokens=0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=total_cost,
        )

        self._audit.record(
            action="analysis.contracts_expiring_checked",
            resource_type="analysis",
            details={
                "window_days": request.window_days,
                "reference_date": ref_date.isoformat(),
                "documents_scanned": len(documents),
                "expiring_count": expiring_count,
                "expired_count": expired_count,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": usage.estimated_cost_usd,
                "latency_ms": latency_ms,
            },
        )
        await self._session.commit()

        return ContractExpiryAnalysisResponse(
            reference_date=ref_date,
            window_days=request.window_days,
            total_documents_scanned=len(documents),
            expiring_count=expiring_count,
            expired_count=expired_count,
            active_outside_window_count=active_outside_count,
            undetermined_count=undetermined_count,
            contracts=visible,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def compare_proposals(
        self,
        request: ProposalComparisonRequest,
    ) -> ProposalComparisonResponse:
        """Compare multiple tenant-owned proposals along explicit criteria with evidence."""
        started = time.perf_counter()
        documents = await self._load_ready_documents(
            request.document_ids,
            require_explicit_ready=True,
        )
        if len(documents) < 2:
            raise AppError(
                "At least 2 distinct ready proposal documents are required for comparison.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="insufficient_documents",
            )

        effective_mode = self._resolve_retrieval_mode(request.retrieval_mode)
        should_rerank = self._reranker is not None and (
            request.use_reranker if request.use_reranker is not None else True
        )
        effective_min_score = (
            request.min_score
            if request.min_score is not None
            else self._settings.rag_min_similarity_score
        )
        candidate_k = min(request.top_k_per_criterion * 2, self._settings.rag_max_top_k)

        template = get_prompt(PROPOSAL_COMPARISON_PROMPT_ID)

        # Pre-embed criteria in one batch when dense retrieval is active.
        embedding_tokens = 0
        embedding_cost = 0.0
        criterion_vectors: dict[str, tuple[float, ...]] = {}
        embedding_model = self._embeddings.model_name
        embedding_version = self._embeddings.model_version
        embedding_dim = self._embeddings.dimension

        if effective_mode in {"dense", "hybrid"}:
            normalized_criteria = [normalize_text(c) for c in request.criteria]
            embed_batch = await self._embeddings.embed_texts(normalized_criteria)
            embedding_tokens = embed_batch.prompt_tokens
            embedding_cost = embed_batch.estimated_cost_usd
            embedding_model = embed_batch.model_name
            embedding_version = embed_batch.model_version
            embedding_dim = embed_batch.dimension
            for criterion, vec in zip(request.criteria, embed_batch.vectors, strict=True):
                criterion_vectors[criterion] = vec

        prompt_tokens = 0
        completion_tokens = 0
        llm_cost = 0.0
        any_reranked = False

        assessments_by_doc: dict[uuid.UUID, list[ProposalCriterionAssessment]] = {
            doc.id: [] for doc in documents
        }
        matrix_rows: list[CriterionComparisonRow] = []

        for criterion in request.criteria:
            normalized_criterion = normalize_text(criterion)
            row_entries: list[ProposalCriterionAssessment] = []

            for doc in documents:
                dense_hits: list[RetrievedChunk] = []
                keyword_hits: list[RetrievedChunk] = []

                if effective_mode in {"dense", "hybrid"}:
                    dense_hits = await self._retriever.retrieve(
                        query_vector=criterion_vectors[criterion],
                        embedding_model=embedding_model,
                        embedding_version=embedding_version,
                        embedding_dim=embedding_dim,
                        top_k=candidate_k,
                        min_score=effective_min_score,
                        document_ids=[doc.id],
                    )
                if effective_mode in {"keyword", "hybrid"} and self._keyword_retriever is not None:
                    keyword_hits = await self._keyword_retriever.retrieve_keyword(
                        query_text=normalized_criterion,
                        top_k=candidate_k,
                        document_ids=[doc.id],
                    )

                if effective_mode == "hybrid":
                    candidates = fuse_reciprocal_rank(
                        [dense_hits, keyword_hits],
                        k=self._settings.rag_rrf_k,
                        top_k=candidate_k if should_rerank else request.top_k_per_criterion,
                    )
                elif effective_mode == "keyword":
                    candidates = keyword_hits[
                        : candidate_k if should_rerank else request.top_k_per_criterion
                    ]
                else:
                    candidates = dense_hits[
                        : candidate_k if should_rerank else request.top_k_per_criterion
                    ]

                if should_rerank and self._reranker is not None and candidates:
                    ranked = await self._reranker.rerank(
                        query=normalized_criterion,
                        chunks=candidates,
                        top_n=request.top_k_per_criterion,
                    )
                    any_reranked = True
                else:
                    ranked = candidates[: request.top_k_per_criterion]

                budgeted, _used = select_chunks_within_budget(
                    ranked,
                    max_context_tokens=self._settings.rag_max_context_tokens,
                    reserved_tokens=260 + estimate_tokens(normalized_criterion),
                )

                cell, cell_usage = await evaluate_proposal_criterion(
                    document=doc,
                    criterion=criterion,
                    retrieved_chunks=budgeted,
                    llm_provider=self._llm,
                )
                prompt_tokens += cell_usage.prompt_tokens
                completion_tokens += cell_usage.completion_tokens
                llm_cost = round(llm_cost + cell_usage.estimated_cost_usd, 8)

                assessments_by_doc[doc.id].append(cell)
                row_entries.append(cell)

            matrix_rows.append(CriterionComparisonRow(criterion=criterion, entries=row_entries))

        doc_summaries: list[ProposalDocumentComparison] = []
        total_grounded_cells = 0
        for doc in documents:
            doc_cells = assessments_by_doc[doc.id]
            grounded_cnt = sum(1 for item in doc_cells if item.grounded)
            total_grounded_cells += grounded_cnt
            doc_summaries.append(
                ProposalDocumentComparison(
                    document_id=doc.id,
                    filename=doc.filename,
                    grounded_criteria_count=grounded_cnt,
                    insufficient_evidence_count=len(doc_cells) - grounded_cnt,
                    assessments=doc_cells,
                )
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        usage = AnalysisUsageSummary(
            embedding_tokens=embedding_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=embedding_tokens + prompt_tokens + completion_tokens,
            estimated_cost_usd=round(embedding_cost + llm_cost, 8),
        )

        self._audit.record(
            action="analysis.proposals_compared",
            resource_type="analysis",
            details={
                "documents_count": len(documents),
                "criteria_count": len(request.criteria),
                "grounded_cells": total_grounded_cells,
                "retrieval_mode": effective_mode,
                "reranked": any_reranked,
                "prompt_id": template.prompt_id,
                "prompt_version": template.version,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": usage.estimated_cost_usd,
                "latency_ms": latency_ms,
            },
        )
        await self._session.commit()

        return ProposalComparisonResponse(
            criteria=list(request.criteria),
            retrieval_mode=effective_mode,
            reranked=any_reranked,
            documents=doc_summaries,
            criteria_matrix=matrix_rows,
            prompt_id=template.prompt_id,
            prompt_version=template.version,
            usage=usage,
            latency_ms=latency_ms,
        )
