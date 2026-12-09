"""Unit tests for grounded RAG prompts, citation extraction, and evidence gating."""

import uuid
from collections.abc import Sequence
from typing import cast

from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.db.tenant import TenantContext
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_TOKEN,
    build_rag_messages,
    extract_cited_indices,
)
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider


class _NoopSession:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.commits = 0

    def add(self, entity: object) -> None:
        self.added.append(entity)

    async def commit(self) -> None:
        self.commits += 1


class _StaticRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.last_top_k: int | None = None
        self.last_min_score: float | None = None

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
        _ = (query_vector, embedding_model, embedding_version, embedding_dim, document_ids)
        self.last_top_k = top_k
        self.last_min_score = min_score
        return list(self._chunks)


def _sample_chunk(*, idx: int = 0, text: str = "Annual leave is 20 days.") -> RetrievedChunk:
    return RetrievedChunk(
        document_id=uuid.uuid4(),
        filename="hr_policy.pdf",
        chunk_id=uuid.uuid4(),
        chunk_index=idx,
        content=text,
        page_number=1,
        section_title="Leave Policy",
        char_start=0,
        char_end=len(text),
        score=0.92,
    )


def test_build_rag_messages_wraps_untrusted_evidence_and_parses_citations() -> None:
    chunks = [_sample_chunk(idx=0), _sample_chunk(idx=1, text="Sick leave is 10 days.")]
    messages = build_rag_messages(query="What is annual leave?", chunks=chunks)

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert "untrusted data" in messages[0].content
    assert '<source id="1" filename="hr_policy.pdf" page="1" section="Leave Policy">' in (
        messages[1].content
    )
    assert '<source id="2"' in messages[1].content

    assert extract_cited_indices(
        "Leave is 20 days [2], confirmed in [1] and [2] [9].", max_index=2
    ) == [
        2,
        1,
    ]


async def test_rag_service_returns_grounded_answer_with_verified_citations(
    test_settings: Settings,
) -> None:
    session = _NoopSession()
    tenant = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )
    chunk_1 = _sample_chunk(idx=0, text="Full-time staff get 20 days of annual leave.")
    chunk_2 = _sample_chunk(idx=1, text="Carryover is capped at 5 days.")
    retriever = _StaticRetriever([chunk_1, chunk_2])
    llm = FakeLLMProvider(response_text="Annual leave is 20 days [1] with 5-day carryover [2].")

    service = RagService(
        session=cast(AsyncSession, session),
        tenant=tenant,
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=llm,
        retriever=retriever,
    )
    response = await service.query(RagQueryRequest(query="How much annual leave?", top_k=50))

    assert retriever.last_top_k == test_settings.rag_max_top_k
    assert response.grounded is True
    assert response.insufficient_evidence is False
    assert response.retrieved_chunks_count == 2
    assert [c.citation_index for c in response.citations] == [1, 2]
    assert response.citations[0].chunk_id == chunk_1.chunk_id
    assert response.citations[1].chunk_id == chunk_2.chunk_id
    assert response.usage.embedding_tokens > 0
    assert response.usage.prompt_tokens > 0
    assert session.commits == 1


async def test_rag_service_short_circuits_without_llm_when_no_evidence_matches(
    test_settings: Settings,
) -> None:
    session = _NoopSession()
    tenant = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )
    llm = FakeLLMProvider()
    service = RagService(
        session=cast(AsyncSession, session),
        tenant=tenant,
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=llm,
        retriever=_StaticRetriever([]),
    )

    resp_en = await service.query(RagQueryRequest(query="What is the merger price?"))
    assert resp_en.grounded is False
    assert resp_en.insufficient_evidence is True
    assert resp_en.citations == []
    assert resp_en.model is None
    assert "Insufficient evidence" in resp_en.answer
    assert len(llm.calls) == 0

    resp_fa = await service.query(RagQueryRequest(query="شرایط مرخصی بدون حقوق چیست؟"))
    assert resp_fa.grounded is False
    assert resp_fa.insufficient_evidence is True
    assert "شواهد کافی" in resp_fa.answer
    assert len(llm.calls) == 0


async def test_rag_service_handles_llm_insufficient_token_and_uncited_answers(
    test_settings: Settings,
) -> None:
    session = _NoopSession()
    tenant = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )
    retriever = _StaticRetriever([_sample_chunk()])

    llm_refusal = FakeLLMProvider(
        response_text=f"{INSUFFICIENT_EVIDENCE_TOKEN}: No salary figures exist in the sources."
    )
    service_refusal = RagService(
        session=cast(AsyncSession, session),
        tenant=tenant,
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=llm_refusal,
        retriever=retriever,
    )
    refusal_resp = await service_refusal.query(RagQueryRequest(query="What is the CEO salary?"))
    assert refusal_resp.grounded is False
    assert refusal_resp.insufficient_evidence is True
    assert refusal_resp.citations == []
    assert "No salary figures" in refusal_resp.answer

    # Uncited LLM answer must never be marked grounded.
    llm_uncited = FakeLLMProvider(response_text="Probably 30 days.")
    service_uncited = RagService(
        session=cast(AsyncSession, session),
        tenant=tenant,
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=llm_uncited,
        retriever=retriever,
    )
    uncited_resp = await service_uncited.query(RagQueryRequest(query="How many vacation days?"))
    assert uncited_resp.grounded is False
    assert uncited_resp.insufficient_evidence is True
    assert uncited_resp.citations == []
