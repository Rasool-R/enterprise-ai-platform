"""Unit tests for citation-verified Server-Sent Events (SSE) RAG streaming."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.rag.schemas import RagCitation, RagQueryResponse, RagUsageSummary
from app.rag.streaming import format_sse_event, stream_verified_rag_response
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


class _EmptyExecuteResult:
    def all(self) -> list[Any]:
        return []


class _EmptyRagSession:
    def add(self, _entity: object) -> None:
        return None

    async def execute(self, _stmt: object) -> _EmptyExecuteResult:
        return _EmptyExecuteResult()

    async def commit(self) -> None:
        return None


def _parse_sse_frames(body: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


async def test_stream_verified_rag_response_emits_deltas_and_bilingual_citations() -> None:
    sample = RagQueryResponse(
        answer="قرارداد پشتیبانی شرکت پارس در تاریخ 1405/12/29 منقضی می‌شود و تمدید آن کتبی است [1].",
        grounded=True,
        insufficient_evidence=False,
        citations=[
            RagCitation(
                citation_index=1,
                document_id=uuid.uuid4(),
                filename="contract_fa.txt",
                chunk_id=uuid.uuid4(),
                chunk_index=0,
                page_number=1,
                section_title="ماده ۱",
                char_start=0,
                char_end=60,
                score=0.92,
                excerpt="قرارداد پشتیبانی شرکت پارس در تاریخ 1405/12/29 منقضی می‌شود.",
            )
        ],
        retrieved_chunks_count=1,
        retrieval_mode="hybrid",
        reranked=True,
        prompt_id="rag_grounded_qa",
        prompt_version="1.0.0",
        context_tokens_used=48,
        model="test-llm-model",
        embedding_model="test-multilingual-embed",
        usage=RagUsageSummary(
            embedding_tokens=10,
            prompt_tokens=90,
            completion_tokens=20,
            total_tokens=120,
            estimated_cost_usd=0.00003,
        ),
        latency_ms=14.2,
    )

    chunks = [frame async for frame in stream_verified_rag_response(sample)]
    frames = _parse_sse_frames("".join(chunks))

    assert frames[0][0] == "status"
    assert frames[0][1]["retrieval_mode"] == "hybrid"

    deltas = [payload["text"] for name, payload in frames if name == "delta"]
    assert len(deltas) >= 2
    assert "".join(deltas) == sample.answer

    final_events = [payload for name, payload in frames if name == "final"]
    assert len(final_events) == 1
    assert final_events[0]["grounded"] is True
    assert final_events[0]["citations"][0]["filename"] == "contract_fa.txt"
    assert frames[-1] == ("done", {"grounded": True})

    raw_frame = format_sse_event("ping", {"ok": True})
    assert raw_frame == 'event: ping\ndata: {"ok": true}\n\n'


async def test_rag_stream_endpoint_requires_auth_and_streams_event_stream(app: FastAPI) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        unauth = await client.post("/api/v1/rag/query/stream", json={"query": "Leave policy?"})
        assert unauth.status_code == 401

    viewer_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )

    async def _viewer() -> TenantContext:
        return viewer_ctx

    async def _session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, _EmptyRagSession())

    app.dependency_overrides[get_tenant_context] = _viewer
    app.dependency_overrides[get_db_session] = _session

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/api/v1/rag/query/stream",
            json={"query": "What is the leave policy?", "retrieval_mode": "hybrid"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        frames = _parse_sse_frames(resp.text)
        final_payload = next(payload for name, payload in frames if name == "final")
        assert final_payload["insufficient_evidence"] is True
        assert final_payload["grounded"] is False
        assert final_payload["prompt_id"] == "rag_grounded_qa"
