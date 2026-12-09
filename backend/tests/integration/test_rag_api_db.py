"""Database integration tests for dense pgvector RAG, citations, and tenant isolation."""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, cast

import pytest
from app.llm.embeddings import EmbeddingBatchResult
from fastapi import FastAPI
from httpx import AsyncClient

from tests.conftest import FakeLLMProvider

pytestmark = pytest.mark.db

_TOKEN_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)


class _LexicalHashEmbeddingProvider:
    """Deterministic bag-of-tokens embedding provider with realistic cosine similarity."""

    def __init__(self, *, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return "lexical-test-embed"

    @property
    def model_version(self) -> str:
        return "v1"

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        vectors: list[tuple[float, ...]] = []
        total_tokens = 0
        for text in texts:
            buckets = [0.0] * self._dimension
            tokens = _TOKEN_RE.findall(text.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self._dimension
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                buckets[idx] += sign
            norm = math.sqrt(sum(v * v for v in buckets)) or 1.0
            vectors.append(tuple(round(v / norm, 6) for v in buckets))
            total_tokens += max(1, len(tokens))
        return EmbeddingBatchResult(
            vectors=tuple(vectors),
            model_name=self.model_name,
            model_version=self.model_version,
            dimension=self._dimension,
            prompt_tokens=total_tokens,
            estimated_cost_usd=round((total_tokens / 1_000_000.0) * 0.02, 8),
        )


async def _register(client: AsyncClient, *, email: str, slug: str) -> dict[str, Any]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": "RAG Tester",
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


async def test_rag_query_returns_persian_and_english_citations_and_filters_by_document(
    db_client: AsyncClient,
    db_app: FastAPI,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    db_app.state.embedding_provider = _LexicalHashEmbeddingProvider(dimension=64)
    fake_llm_provider.response_text = "According to the policy, annual leave is 20 days [1]."

    org = await _register(db_client, email="rag-a@example.com", slug="rag-org-a")
    headers = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    en_doc_id = await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="hr_policy.txt",
        content=(
            "Section 1: Annual Leave\n\n"
            "Full-time employees receive 20 days of paid annual leave each calendar year."
        ),
    )
    fa_doc_id = await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="gharardad.txt",
        content=(
            "ماده ۱: مدت قرارداد\n\n"
            "قرارداد پشتیبانی نرم‌افزاری در تاریخ ۱۴۰۵/۱۲/۲۹ منقضی می‌شود و تمدید آن کتبی است."
        ),
    )

    en_resp = await db_client.post(
        "/api/v1/rag/query",
        headers=headers,
        json={"query": "paid annual leave days employees", "top_k": 3, "min_score": 0.2},
    )
    assert en_resp.status_code == 200
    en_body = en_resp.json()
    assert en_body["grounded"] is True
    assert en_body["insufficient_evidence"] is False
    assert len(en_body["citations"]) == 1
    assert en_body["citations"][0]["document_id"] == en_doc_id
    assert en_body["citations"][0]["filename"] == "hr_policy.txt"
    assert en_body["citations"][0]["page_number"] == 1
    assert en_body["usage"]["total_tokens"] > 0

    fake_llm_provider.response_text = "بر اساس ماده 1، قرارداد در تاریخ 1405/12/29 منقضی می‌شود [1]."
    fa_resp = await db_client.post(
        "/api/v1/rag/query",
        headers=headers,
        json={
            "query": "تاریخ انقضا و تمدید قرارداد پشتیبانی نرم‌افزاری",
            "top_k": 3,
            "min_score": 0.2,
            "document_ids": [fa_doc_id],
        },
    )
    assert fa_resp.status_code == 200
    fa_body = fa_resp.json()
    assert fa_body["grounded"] is True
    assert fa_body["citations"][0]["document_id"] == fa_doc_id
    assert fa_body["citations"][0]["filename"] == "gharardad.txt"

    # Audit log records metadata only without raw query or document text.
    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers)
    assert audits.status_code == 200
    rag_audits = [e for e in audits.json() if e["action"] == "rag.query_executed"]
    assert len(rag_audits) == 2
    assert "annual leave" not in str(rag_audits)
    assert "قرارداد" not in str(rag_audits)


async def test_rag_query_enforces_cross_tenant_isolation_and_insufficient_evidence(
    db_client: AsyncClient,
    db_app: FastAPI,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    db_app.state.embedding_provider = _LexicalHashEmbeddingProvider(dimension=64)

    org_a = await _register(db_client, email="iso-a@example.com", slug="rag-iso-a")
    org_b = await _register(db_client, email="iso-b@example.com", slug="rag-iso-b")
    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="secret_alpha.txt",
        content="Section 1: Confidential\n\nProject Apollo launch budget is 950000 USD.",
    )

    calls_before = len(fake_llm_provider.calls)

    # Tenant B must never retrieve Tenant A's indexed chunks.
    cross_resp = await db_client.post(
        "/api/v1/rag/query",
        headers=headers_b,
        json={"query": "Project Apollo launch budget USD", "min_score": -1.0},
    )
    assert cross_resp.status_code == 200
    cross_body = cross_resp.json()
    assert cross_body["grounded"] is False
    assert cross_body["insufficient_evidence"] is True
    assert cross_body["retrieved_chunks_count"] == 0
    assert cross_body["citations"] == []
    assert len(fake_llm_provider.calls) == calls_before

    # High similarity threshold with unrelated query in Tenant A also triggers refusal gate.
    unmatched = await db_client.post(
        "/api/v1/rag/query",
        headers=headers_a,
        json={"query": "quantum submarine navigation protocol", "min_score": 0.9},
    )
    assert unmatched.status_code == 200
    unmatched_body = unmatched.json()
    assert unmatched_body["grounded"] is False
    assert unmatched_body["insufficient_evidence"] is True
    assert unmatched_body["citations"] == []
    assert len(fake_llm_provider.calls) == calls_before
