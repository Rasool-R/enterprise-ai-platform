"""Grounded RAG orchestration with hybrid retrieval, reranking, budgets, and memory."""

import time
import uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations.models import Conversation, ConversationMessage
from app.conversations.repository import ConversationMessageRepository, ConversationRepository
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.metrics import MetricsCollector
from app.core.tracing import LLMTracer, TraceEvent
from app.db.tenant import TenantContext
from app.ingestion.normalizer import detect_language, normalize_text
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.rag.fusion import fuse_reciprocal_rank
from app.rag.memory import (
    MemoryTurn,
    build_memory_window,
    estimate_tokens,
    format_memory_context,
    rewrite_followup_query,
    select_chunks_within_budget,
)
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_TOKEN,
    build_rag_messages,
    extract_cited_indices,
    get_rag_qa_prompt,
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
_SYSTEM_PROMPT_OVERHEAD_TOKENS = 220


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


def _derive_conversation_title(query: str) -> str:
    cleaned = " ".join(query.strip().split())
    if len(cleaned) <= 80:
        return cleaned
    return f"{cleaned[:77].rstrip()}..."


class RagService:
    """Executes tenant-scoped RAG with hybrid RRF, reranking, budgets, and memory."""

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
        tracer: LLMTracer | None = None,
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
        self._tracer = tracer
        self._audit = AuditService(session=session, tenant=tenant)

    def _resolve_retrieval_mode(self, requested: RetrievalMode | None) -> RetrievalMode:
        mode: RetrievalMode = requested or self._settings.rag_retrieval_mode
        if mode in {"hybrid", "keyword"} and self._keyword_retriever is None:
            return "dense"
        return mode

    async def query(self, request: RagQueryRequest) -> RagQueryResponse:
        """Retrieve relevant chunks, apply memory and token budgets, and return cited answer."""
        started = time.perf_counter()
        normalized_query = normalize_text(request.query)
        query_lang = detect_language(normalized_query)
        qa_prompt = get_rag_qa_prompt()

        conversation: Conversation | None = None
        prior_turns: list[MemoryTurn] = []
        memory_context = ""
        memory_tokens = 0
        rewritten_query: str | None = None
        rewrite_prompt_tokens = 0
        rewrite_completion_tokens = 0
        rewrite_cost_usd = 0.0
        retrieval_query = normalized_query

        if request.conversation_id is not None:
            conv_repo = ConversationRepository(session=self._session, tenant=self._tenant)
            msg_repo = ConversationMessageRepository(session=self._session, tenant=self._tenant)
            conversation = await conv_repo.get_owned_by_id(request.conversation_id)
            if conversation is None:
                raise NotFoundError("Conversation not found.")

            prior_messages = await msg_repo.list_for_conversation(conversation.id)
            for msg in prior_messages:
                if msg.role == "user":
                    prior_turns.append(MemoryTurn(role="user", content=msg.content))
                elif msg.role == "assistant":
                    prior_turns.append(MemoryTurn(role="assistant", content=msg.content))

            memory_window = build_memory_window(
                prior_turns,
                existing_summary=conversation.summary,
                already_summarized_count=conversation.summarized_message_count,
                max_window_messages=self._settings.conversation_max_window_messages,
                max_memory_tokens=self._settings.conversation_max_memory_tokens,
            )
            memory_context = format_memory_context(memory_window)
            memory_tokens = memory_window.estimated_tokens

            should_rewrite = (
                request.rewrite_followup
                if request.rewrite_followup is not None
                else self._settings.rag_enable_followup_rewrite
            )
            if should_rewrite and memory_context:
                rewrite_result = await rewrite_followup_query(
                    query=normalized_query,
                    window=memory_window,
                    llm_provider=self._llm,
                )
                rewrite_prompt_tokens = rewrite_result.prompt_tokens
                rewrite_completion_tokens = rewrite_result.completion_tokens
                rewrite_cost_usd = rewrite_result.estimated_cost_usd
                retrieval_query = normalize_text(rewrite_result.rewritten_query)
                if rewrite_result.was_rewritten:
                    rewritten_query = rewrite_result.rewritten_query

        effective_top_k = min(
            request.top_k if request.top_k is not None else self._settings.rag_default_top_k,
            self._settings.rag_max_top_k,
        )
        effective_min_score = (
            request.min_score if request.min_score is not None else self._settings.rag_min_similarity_score
        )
        effective_mode = self._resolve_retrieval_mode(request.retrieval_mode)
        should_rerank = self._reranker is not None and (
            request.use_reranker if request.use_reranker is not None else True
        )

        needs_pool = effective_mode == "hybrid" or should_rerank
        candidate_k = (
            min(effective_top_k * 2, self._settings.rag_max_top_k) if needs_pool else effective_top_k
        )

        embedding_tokens = 0
        embedding_cost = 0.0
        embedding_model = self._embeddings.model_name
        dense_hits: list[RetrievedChunk] = []
        keyword_hits: list[RetrievedChunk] = []

        if effective_mode in {"dense", "hybrid"}:
            embed_result = await self._embeddings.embed_texts([retrieval_query])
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
                query_text=retrieval_query,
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
            ranked_chunks = await self._reranker.rerank(
                query=retrieval_query,
                chunks=candidates,
                top_n=effective_top_k,
            )
            reranked = True
        else:
            ranked_chunks = candidates[:effective_top_k]

        reserved_tokens = _SYSTEM_PROMPT_OVERHEAD_TOKENS + memory_tokens + estimate_tokens(normalized_query)
        retrieved, evidence_tokens = select_chunks_within_budget(
            ranked_chunks,
            max_context_tokens=self._settings.rag_max_context_tokens,
            reserved_tokens=reserved_tokens,
        )
        context_tokens_used = memory_tokens + evidence_tokens

        if not retrieved:
            answer = insufficient_evidence_message(query_lang)
            grounded = False
            insufficient_evidence = True
            citations: list[RagCitation] = []
            llm_model: str | None = self._llm.model_name if rewrite_prompt_tokens > 0 else None
            prompt_tokens = rewrite_prompt_tokens
            completion_tokens = rewrite_completion_tokens
            total_cost = round(embedding_cost + rewrite_cost_usd, 8)
        else:
            messages = build_rag_messages(
                query=normalized_query,
                chunks=retrieved,
                memory_context=memory_context or None,
                prompt_version=qa_prompt.version,
            )
            completion = await self._llm.complete(messages)
            llm_model = completion.model
            prompt_tokens = rewrite_prompt_tokens + completion.usage.prompt_tokens
            completion_tokens = rewrite_completion_tokens + completion.usage.completion_tokens
            total_cost = round(
                embedding_cost + rewrite_cost_usd + completion.usage.estimated_cost_usd,
                8,
            )

            raw_answer = completion.content.strip()
            flagged_insufficient = raw_answer.upper().startswith(INSUFFICIENT_EVIDENCE_TOKEN)
            cited_indices = (
                [] if flagged_insufficient else extract_cited_indices(raw_answer, max_index=len(retrieved))
            )

            if flagged_insufficient:
                explanation = raw_answer[len(INSUFFICIENT_EVIDENCE_TOKEN) :].lstrip(" :-\n")
                answer = explanation or insufficient_evidence_message(query_lang)
                grounded = False
                insufficient_evidence = True
                citations = []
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
        usage = RagUsageSummary(
            embedding_tokens=embedding_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=embedding_tokens + prompt_tokens + completion_tokens,
            estimated_cost_usd=total_cost,
        )

        if conversation is not None:
            await self._persist_conversation_turn(
                conversation=conversation,
                prior_turns=prior_turns,
                user_query=request.query,
                rewritten_query=rewritten_query,
                answer=answer,
                citations=citations,
                grounded=grounded,
                prompt_id=qa_prompt.prompt_id,
                prompt_version=qa_prompt.version,
                usage=usage,
            )

        if self._metrics is not None:
            self._metrics.record_rag_query(
                grounded=grounded,
                retrieved_count=len(retrieved),
                duration_seconds=duration_seconds,
                embedding_model=embedding_model,
                llm_model=llm_model,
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
            conversation_id=conversation.id if conversation is not None else None,
            was_rewritten=rewritten_query is not None,
            prompt_id=qa_prompt.prompt_id,
            prompt_version=qa_prompt.version,
            context_tokens_used=context_tokens_used,
            llm_model=llm_model,
            embedding_model=embedding_model,
            usage=usage,
            latency_ms=latency_ms,
        )

        if self._tracer is not None:
            req_id = structlog.contextvars.get_contextvars().get("request_id")
            await self._tracer.emit(
                TraceEvent.from_duration(
                    name="rag.query",
                    latency_ms=latency_ms,
                    trace_id=str(req_id) if req_id else None,
                    organization_id=str(self._tenant.organization_id),
                    user_id=str(self._tenant.user_id),
                    input_data={
                        "query_chars": len(request.query),
                        "language": query_lang,
                        "retrieval_mode": effective_mode,
                        "reranked": reranked,
                        "has_conversation": conversation is not None,
                        "was_rewritten": rewritten_query is not None,
                    },
                    output_data={
                        "grounded": grounded,
                        "insufficient_evidence": insufficient_evidence,
                        "retrieved_chunks_count": len(retrieved),
                        "cited_chunks_count": len(citations),
                    },
                    metadata={
                        "prompt_id": qa_prompt.prompt_id,
                        "prompt_version": qa_prompt.version,
                        "embedding_model": embedding_model,
                        "context_tokens_used": context_tokens_used,
                    },
                    model=llm_model,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    estimated_cost_usd=usage.estimated_cost_usd,
                    status="ok" if grounded else "insufficient_evidence",
                )
            )

        return RagQueryResponse(
            answer=answer,
            grounded=grounded,
            insufficient_evidence=insufficient_evidence,
            citations=citations,
            retrieved_chunks_count=len(retrieved),
            retrieval_mode=effective_mode,
            reranked=reranked,
            conversation_id=conversation.id if conversation is not None else None,
            rewritten_query=rewritten_query,
            prompt_id=qa_prompt.prompt_id,
            prompt_version=qa_prompt.version,
            context_tokens_used=context_tokens_used,
            model=llm_model,
            embedding_model=embedding_model,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def _persist_conversation_turn(
        self,
        *,
        conversation: Conversation,
        prior_turns: list[MemoryTurn],
        user_query: str,
        rewritten_query: str | None,
        answer: str,
        citations: list[RagCitation],
        grounded: bool,
        prompt_id: str,
        prompt_version: str,
        usage: RagUsageSummary,
    ) -> None:
        msg_repo = ConversationMessageRepository(session=self._session, tenant=self._tenant)
        next_seq = await msg_repo.next_sequence_number(conversation.id)

        user_msg = ConversationMessage(
            id=uuid.uuid4(),
            organization_id=self._tenant.organization_id,
            conversation_id=conversation.id,
            sequence_number=next_seq,
            role="user",
            content=user_query,
            rewritten_query=rewritten_query,
            citations=[],
            grounded=None,
            prompt_id=None,
            prompt_version=None,
            token_count=estimate_tokens(user_query),
            estimated_cost_usd=0.0,
        )
        assistant_msg = ConversationMessage(
            id=uuid.uuid4(),
            organization_id=self._tenant.organization_id,
            conversation_id=conversation.id,
            sequence_number=next_seq + 1,
            role="assistant",
            content=answer,
            rewritten_query=rewritten_query,
            citations=[c.model_dump(mode="json") for c in citations],
            grounded=grounded,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            token_count=usage.total_tokens,
            estimated_cost_usd=usage.estimated_cost_usd,
        )
        msg_repo.add(user_msg)
        msg_repo.add(assistant_msg)

        if conversation.title == "New Conversation":
            conversation.title = _derive_conversation_title(user_query)

        all_turns_after = [
            *prior_turns,
            MemoryTurn(role="user", content=user_query),
            MemoryTurn(role="assistant", content=answer),
        ]
        updated_window = build_memory_window(
            all_turns_after,
            existing_summary=conversation.summary,
            already_summarized_count=conversation.summarized_message_count,
            max_window_messages=self._settings.conversation_max_window_messages,
            max_memory_tokens=self._settings.conversation_max_memory_tokens,
        )
        conversation.summary = updated_window.summary
        conversation.summarized_message_count = updated_window.summarized_count
        conversation.total_tokens_used += usage.total_tokens
        conversation.total_cost_usd = round(
            conversation.total_cost_usd + usage.estimated_cost_usd,
            8,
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
        conversation_id: uuid.UUID | None,
        was_rewritten: bool,
        prompt_id: str,
        prompt_version: str,
        context_tokens_used: int,
        llm_model: str | None,
        embedding_model: str,
        usage: RagUsageSummary,
        latency_ms: float,
    ) -> None:
        self._audit.record(
            action="rag.query_executed",
            resource_type="rag_query",
            resource_id=conversation_id,
            details={
                "retrieved_chunks_count": retrieved_count,
                "cited_chunks_count": cited_count,
                "grounded": grounded,
                "insufficient_evidence": insufficient_evidence,
                "retrieval_mode": retrieval_mode,
                "reranked": reranked,
                "has_conversation": conversation_id is not None,
                "was_rewritten": was_rewritten,
                "prompt_id": prompt_id,
                "prompt_version": prompt_version,
                "context_tokens_used": context_tokens_used,
                "llm_model": llm_model,
                "embedding_model": embedding_model,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": usage.estimated_cost_usd,
                "latency_ms": latency_ms,
            },
        )
        await self._session.commit()
