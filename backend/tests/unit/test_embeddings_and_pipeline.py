"""Unit tests for the OpenAI-compatible embedding provider and document route RBAC."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import cast

import httpx
import pytest
from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.core.exceptions import ServiceUnavailableError
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.embeddings import OpenAICompatibleEmbeddingProvider
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def test_embedding_provider_batches_retries_and_accounts_cost() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers["Authorization"] == "Bearer sk-test-key"
        body = json.loads(request.content)
        batch = body["input"]
        if calls == 1:
            return httpx.Response(503, json={"error": "temporary outage"})
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [0.25, 0.5, 0.75, 1.0]}
                    for idx, _ in enumerate(batch)
                ],
                "usage": {"prompt_tokens": len(batch) * 10},
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        api_base_url="https://api.example.test/v1",
        api_key="sk-test-key",
        model_name="text-embedding-3-small",
        model_version="v1",
        dimension=4,
        batch_size=2,
        max_retries=2,
        backoff_base_seconds=0.0,
        cost_per_1m_tokens=0.02,
        transport=httpx.MockTransport(_handler),
    )

    result = await provider.embed_texts(["alpha", "beta", "gamma"])

    assert calls == 3  # 1 failed retry + batch 1 + batch 2
    assert len(result.vectors) == 3
    assert result.dimension == 4
    assert result.model_name == "text-embedding-3-small"
    assert result.model_version == "v1"
    assert result.prompt_tokens == 30
    assert result.estimated_cost_usd == pytest.approx(0.0000006)


async def test_embedding_provider_rejects_missing_key_and_dimension_mismatch() -> None:
    unconfigured = OpenAICompatibleEmbeddingProvider(
        api_base_url="https://api.example.test/v1",
        api_key="",
        model_name="text-embedding-3-small",
        model_version="v1",
        dimension=4,
    )
    with pytest.raises(ServiceUnavailableError):
        await unconfigured.embed_texts(["hello"])

    def _bad_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
        )

    mismatched = OpenAICompatibleEmbeddingProvider(
        api_base_url="https://api.example.test/v1",
        api_key="sk-test-key",
        model_name="text-embedding-3-small",
        model_version="v1",
        dimension=4,
        transport=httpx.MockTransport(_bad_dim_handler),
    )
    with pytest.raises(ServiceUnavailableError):
        await mismatched.embed_texts(["hello"])


async def test_ingest_and_delete_routes_enforce_rbac_permissions(app: FastAPI) -> None:
    doc_id = uuid.uuid4()
    member_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.MEMBER,
    )

    async def _member() -> TenantContext:
        return member_ctx

    async def _noop_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, object())

    app.dependency_overrides[get_tenant_context] = _member
    app.dependency_overrides[get_db_session] = _noop_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Member lacks DOCUMENTS_DELETE permission.
        del_resp = await client.delete(f"/api/v1/documents/{doc_id}")
        assert del_resp.status_code == 403
        assert del_resp.json()["error_code"] == "forbidden"

    viewer_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )

    async def _viewer() -> TenantContext:
        return viewer_ctx

    app.dependency_overrides[get_tenant_context] = _viewer

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Viewer lacks DOCUMENTS_WRITE permission.
        ingest_resp = await client.post(f"/api/v1/documents/{doc_id}/ingest")
        assert ingest_resp.status_code == 403
        assert ingest_resp.json()["error_code"] == "forbidden"
