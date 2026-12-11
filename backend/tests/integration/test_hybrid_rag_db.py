"""Database integration tests for PostgreSQL FTS keyword, hybrid RRF, and reranked RAG."""

from typing import Any, cast

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.conftest import FakeLLMProvider

pytestmark = pytest.mark.db


async def _register(client: AsyncClient, *, email: str, slug: str) -> dict[str, Any]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": f"Owner {slug}",
            "organization_name": slug,
            "organization_slug": slug,
        },
    )
    assert resp.status_code == 201
    return cast(dict[str, Any], resp.json())


async def _upload_and_ingest(
    client: AsyncClient,
    *,
    headers: dict[str, str],
    filename: str,
    content: str,
) -> str:
    up = await client.post(
        "/api/v1/documents",
        headers=headers,
        files={"file": (filename, content.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 201
    doc_id = str(up.json()["id"])

    ing = await client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers)
    assert ing.status_code == 200
    assert ing.json()["status"] == "ready"
    return doc_id


async def test_postgresql_fts_hybrid_rrf_rerank_and_cross_tenant_isolation(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_llm_provider: FakeLLMProvider,
) -> None:
    # Verify GIN FTS index created by migration 0008 exists in PostgreSQL.
    async with db_session_factory() as session:
        index_name = await session.scalar(
            text(
                "SELECT indexname FROM pg_indexes "
                "WHERE tablename = 'document_chunks' "
                "AND indexname = 'ix_document_chunks_content_fts'"
            )
        )
        assert index_name == "ix_document_chunks_content_fts"

    org_a = await _register(db_client, email="hyb-a@example.com", slug="hyb-org-a")
    org_b = await _register(db_client, email="hyb-b@example.com", slug="hyb-org-b")
    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    en_doc_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="contract_cnt_9042.txt",
        content=(
            "Section 1: Reference CNT-9042-IR\n\n"
            "Contract CNT-9042-IR with Orion Cloud expires on 2027-04-30 at 62000 USD."
        ),
    )
    fa_doc_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="contract_prs_405.txt",
        content=(
            "ماده ۱: قرارداد کد PRS-405\n\n"
            "قرارداد پشتیبانی شرکت پارس با شناسه PRS-405 در تاریخ ۱۴۰۵/۱۲/۲۹ منقضی می‌شود."
        ),
    )

    # Keyword-only FTS retrieval finds exact English identifier without embedding tokens.
    fake_llm_provider.response_text = "Contract CNT-9042-IR expires on 2027-04-30 [1]."
    kw_resp = await db_client.post(
        "/api/v1/rag/query",
        headers=headers_a,
        json={
            "query": "CNT-9042-IR expiry Orion Cloud",
            "top_k": 3,
            "retrieval_mode": "keyword",
            "use_reranker": False,
        },
    )
    assert kw_resp.status_code == 200
    kw_body = kw_resp.json()
    assert kw_body["grounded"] is True
    assert kw_body["retrieval_mode"] == "keyword"
    assert kw_body["reranked"] is False
    assert kw_body["usage"]["embedding_tokens"] == 0
    assert kw_body["citations"][0]["document_id"] == en_doc_id

    # Hybrid RRF + Reranker retrieves Persian contract accurately.
    fake_llm_provider.response_text = "قرارداد PRS-405 در تاریخ 1405/12/29 منقضی می‌شود [1]."
    hyb_resp = await db_client.post(
        "/api/v1/rag/query",
        headers=headers_a,
        json={
            "query": "تاریخ انقضای قرارداد پشتیبانی شرکت پارس PRS-405",
            "top_k": 3,
            "min_score": 0.9,  # Force keyword branch to rescue even if dense threshold is strict.
            "retrieval_mode": "hybrid",
            "use_reranker": True,
        },
    )
    assert hyb_resp.status_code == 200
    hyb_body = hyb_resp.json()
    assert hyb_body["grounded"] is True
    assert hyb_body["retrieval_mode"] == "hybrid"
    assert hyb_body["reranked"] is True
    assert hyb_body["citations"][0]["document_id"] == fa_doc_id

    # Cross-tenant isolation: Org B gets zero hits in keyword and hybrid modes.
    for mode in ("keyword", "hybrid"):
        cross = await db_client.post(
            "/api/v1/rag/query",
            headers=headers_b,
            json={
                "query": "CNT-9042-IR Orion Cloud 62000",
                "retrieval_mode": mode,
                "min_score": -1.0,
            },
        )
        assert cross.status_code == 200
        assert cross.json()["grounded"] is False
        assert cross.json()["retrieved_chunks_count"] == 0
        assert cross.json()["citations"] == []
