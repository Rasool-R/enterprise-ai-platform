"""Unit tests for versioned prompts, memory windowing, follow-up rewrite, and token budgets."""

import uuid
from collections.abc import Sequence
from typing import cast

import pytest
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.db.tenant import TenantContext
from app.prompts.registry import get_prompt, list_prompts
from app.rag.memory import (
    MemoryTurn,
    build_memory_window,
    format_memory_context,
    rewrite_followup_query,
    select_chunks_within_budget,
)
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider


class _NoopSession:
    def add(self, _entity: object) -> None:
        return None

    async def commit(self) -> None:
        return None


class _StaticRetriever:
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


def _make_chunk(text: str, *, idx: int = 0, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=uuid.uuid4(),
        filename="policy.txt",
        chunk_id=uuid.uuid4(),
        chunk_index=idx,
        content=text,
        page_number=1,
        section_title="Policy",
        char_start=0,
        char_end=len(text),
        score=score,
    )


def test_versioned_prompt_registry_loads_templates_and_rejects_missing() -> None:
    prompts = list_prompts()
    ids = {tpl.prompt_id for tpl in prompts}
    assert {"rag_grounded_qa", "followup_rewrite"}.issubset(ids)

    qa = get_prompt("rag_grounded_qa", version="1.0.0")
    assert qa.version == "1.0.0"
    assert "{evidence_text}" in qa.user_template

    rewrite = get_prompt("followup_rewrite")
    assert rewrite.version == "1.0.0"
    assert "{history_text}" in rewrite.user_template

    with pytest.raises(KeyError):
        get_prompt("non_existent_prompt")


def test_memory_window_folds_older_turns_into_rolling_summary_within_budget() -> None:
    turns = [
        MemoryTurn(role="user", content="What is the Alpha Cloud contract expiry date?"),
        MemoryTurn(role="assistant", content="Alpha Cloud expires on 2027-01-15 [1]."),
        MemoryTurn(role="user", content="Who is the contract owner?"),
        MemoryTurn(role="assistant", content="Procurement owns the renewal process [1]."),
        MemoryTurn(role="user", content="How many days notice is required?"),
        MemoryTurn(role="assistant", content="30 days written notice is required [1]."),
    ]

    window = build_memory_window(
        turns,
        max_window_messages=2,
        max_memory_tokens=200,
    )
    assert window.summarized_count == 4
    assert window.summary is not None
    assert "Alpha Cloud" in window.summary
    assert len(window.recent_turns) == 2
    assert window.recent_turns[-1].content == "30 days written notice is required [1]."
    assert window.estimated_tokens <= 200

    formatted = format_memory_context(window)
    assert "Earlier conversation summary:" in formatted
    assert "Recent turns:" in formatted


def test_select_chunks_within_budget_deduplicates_and_enforces_token_cap() -> None:
    c1 = _make_chunk("Annual leave is 20 days per year for full-time staff.", idx=0)
    c_dup = _make_chunk("Annual leave is 20 days per year for full-time staff.", idx=1)
    c_large = _make_chunk("Long policy details. " * 200, idx=2)

    selected, used = select_chunks_within_budget(
        [c1, c_dup, c_large],
        max_context_tokens=160,
        reserved_tokens=40,
    )
    assert len(selected) == 1
    assert selected[0].chunk_id == c1.chunk_id
    assert used <= 120


async def test_rewrite_followup_query_cleans_output_and_accounts_tokens() -> None:
    window = build_memory_window(
        [
            MemoryTurn(role="user", content="قرارداد شرکت پارس کی منقضی می‌شود؟"),
            MemoryTurn(role="assistant", content="در تاریخ 1405/12/29 منقضی می‌شود [1]."),
        ]
    )
    llm = FakeLLMProvider(
        response_text='Standalone search query: "شرایط تمدید قرارداد پشتیبانی شرکت پارس چیست؟"'
    )

    result = await rewrite_followup_query(
        query="شرایط تمدید آن چیست؟",
        window=window,
        llm_provider=llm,
    )
    assert result.was_rewritten is True
    assert result.rewritten_query == "شرایط تمدید قرارداد پشتیبانی شرکت پارس چیست؟"
    assert result.prompt_id == "followup_rewrite"
    assert result.prompt_version == "1.0.0"
    assert result.total_tokens > 0
    assert result.estimated_cost_usd > 0.0


async def test_rag_service_emits_prompt_metadata_and_context_tokens(
    test_settings: Settings,
) -> None:
    chunk = _make_chunk("Annual leave is 20 days.")
    service = RagService(
        session=cast(AsyncSession, _NoopSession()),
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            role=OrganizationRole.VIEWER,
        ),
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=FakeLLMProvider(response_text="Annual leave is 20 days [1]."),
        retriever=_StaticRetriever([chunk]),
    )
    resp = await service.query(RagQueryRequest(query="How many annual leave days?"))

    assert resp.grounded is True
    assert resp.prompt_id == "rag_grounded_qa"
    assert resp.prompt_version == "1.0.0"
    assert resp.context_tokens_used > 0
    assert resp.conversation_id is None
    assert resp.rewritten_query is None
