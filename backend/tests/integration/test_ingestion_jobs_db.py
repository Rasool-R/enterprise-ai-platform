"""Database integration tests for async Celery ingestion jobs, retries, and RLS."""

import uuid
from collections.abc import Sequence
from typing import Any, cast

import pytest
from app.core.exceptions import ServiceUnavailableError
from app.ingestion.extractors import default_extractor_registry
from app.llm.embeddings import EmbeddingBatchResult
from app.workers.tasks import execute_ingestion_job
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.conftest import FakeEmbeddingProvider, FakeIngestionDispatcher

pytestmark = pytest.mark.db


class _FlakyEmbeddingProvider:
    """Fails once with transient 503 then delegates to a deterministic embedding provider."""

    def __init__(self, *, failures_remaining: int = 1) -> None:
        self._failures_remaining = failures_remaining
        self._delegate = FakeEmbeddingProvider()

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @property
    def model_version(self) -> str:
        return self._delegate.model_version

    @property
    def dimension(self) -> int:
        return self._delegate.dimension

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        if self._failures_remaining > 0:
            self._failures_remaining -= 1
            raise ServiceUnavailableError("Temporary embedding provider outage.")
        return await self._delegate.embed_texts(texts)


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


async def test_async_ingestion_idempotency_retry_recovery_isolation_and_rls(
    db_client: AsyncClient,
    db_app: FastAPI,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_ingestion_dispatcher: FakeIngestionDispatcher,
) -> None:
    org_a = await _register(db_client, email="job-a@example.com", slug="job-org-a")
    org_b = await _register(db_client, email="job-b@example.com", slug="job-org-b")
    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    upload = await db_client.post(
        "/api/v1/documents",
        headers=headers_a,
        files={
            "file": (
                "async_policy.txt",
                "ماده ۱: سیاست پشتیبان‌گیری روزانه سرورها الزامی است.".encode(),
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    doc_id = uuid.UUID(upload.json()["id"])

    # Enqueue async ingestion returns 202 Accepted and dispatches once.
    queued_resp = await db_client.post(
        f"/api/v1/documents/{doc_id}/ingest/async",
        headers=headers_a,
    )
    assert queued_resp.status_code == 202
    job_body = queued_resp.json()
    job_id = uuid.UUID(job_body["id"])
    assert job_body["status"] == "queued"
    assert job_body["attempt_count"] == 0
    assert len(fake_ingestion_dispatcher.enqueued) == 1

    # Duplicate async request while job is active returns the same job idempotently.
    dup_resp = await db_client.post(
        f"/api/v1/documents/{doc_id}/ingest/async",
        headers=headers_a,
    )
    assert dup_resp.status_code == 202
    assert dup_resp.json()["id"] == str(job_id)
    assert len(fake_ingestion_dispatcher.enqueued) == 1

    # Cross-tenant isolation: Org B cannot inspect Org A's job or document jobs.
    assert (await db_client.get(f"/api/v1/jobs/{job_id}", headers=headers_b)).status_code == 404
    assert (
        await db_client.get(f"/api/v1/documents/{doc_id}/jobs", headers=headers_b)
    ).status_code == 404

    org_a_id = uuid.UUID(org_a["organization"]["id"])
    user_a_id = uuid.UUID(org_a["user"]["id"])
    flaky_embedder = _FlakyEmbeddingProvider(failures_remaining=1)

    # Attempt 1: transient 503 transitions job to retrying with backoff countdown.
    first_outcome = await execute_ingestion_job(
        session_factory=db_session_factory,
        settings=db_app.state.settings,
        storage=db_app.state.storage_backend,
        embedding_provider=flaky_embedder,
        extractor_registry=default_extractor_registry(),
        job_id=job_id,
        organization_id=org_a_id,
        user_id=user_a_id,
        metrics=db_app.state.metrics,
    )
    assert first_outcome.status == "retrying"
    assert first_outcome.retryable is True
    assert first_outcome.countdown_seconds == 5
    assert first_outcome.attempt_count == 1

    retrying_resp = await db_client.get(f"/api/v1/jobs/{job_id}", headers=headers_a)
    assert retrying_resp.status_code == 200
    assert retrying_resp.json()["status"] == "retrying"
    assert retrying_resp.json()["error_code"] == "service_unavailable"

    # Attempt 2: succeeds, indexes chunks into pgvector, and updates document to ready.
    second_outcome = await execute_ingestion_job(
        session_factory=db_session_factory,
        settings=db_app.state.settings,
        storage=db_app.state.storage_backend,
        embedding_provider=flaky_embedder,
        extractor_registry=default_extractor_registry(),
        job_id=job_id,
        organization_id=org_a_id,
        user_id=user_a_id,
        metrics=db_app.state.metrics,
    )
    assert second_outcome.status == "succeeded"
    assert second_outcome.retryable is False
    assert second_outcome.attempt_count == 2

    done_job = await db_client.get(f"/api/v1/jobs/{job_id}", headers=headers_a)
    assert done_job.status_code == 200
    assert done_job.json()["status"] == "succeeded"
    assert done_job.json()["result_summary"]["chunk_count"] >= 1

    doc_after = await db_client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert doc_after.status_code == 200
    assert doc_after.json()["status"] == "ready"

    jobs_list = await db_client.get("/api/v1/jobs?status=succeeded", headers=headers_a)
    assert jobs_list.status_code == 200
    assert [item["id"] for item in jobs_list.json()] == [str(job_id)]

    # Verify PostgreSQL RLS is enabled and forced on ingestion_jobs.
    async with db_session_factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT relrowsecurity, relforcerowsecurity "
                    "FROM pg_class WHERE relname = 'ingestion_jobs'"
                )
            )
        ).one()
        assert row[0] is True
        assert row[1] is True


async def test_async_ingestion_handles_terminal_failure_and_broker_outage(
    db_client: AsyncClient,
    db_app: FastAPI,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_ingestion_dispatcher: FakeIngestionDispatcher,
) -> None:
    org = await _register(db_client, email="job-fail@example.com", slug="job-fail-org")
    headers = {"Authorization": f"Bearer {org['tokens']['access_token']}"}
    org_id = uuid.UUID(org["organization"]["id"])
    user_id = uuid.UUID(org["user"]["id"])

    # Upload a syntactically prefixed but corrupted PDF (passes upload check, fails extraction).
    bad_pdf = await db_client.post(
        "/api/v1/documents",
        headers=headers,
        files={"file": ("broken.pdf", b"%PDF-1.4 corrupted-bytes", "application/pdf")},
    )
    assert bad_pdf.status_code == 201
    bad_doc_id = uuid.UUID(bad_pdf.json()["id"])

    queued = await db_client.post(
        f"/api/v1/documents/{bad_doc_id}/ingest/async",
        headers=headers,
    )
    assert queued.status_code == 202
    bad_job_id = uuid.UUID(queued.json()["id"])

    # Extraction 422 error is non-retryable and marks job failed immediately.
    outcome = await execute_ingestion_job(
        session_factory=db_session_factory,
        settings=db_app.state.settings,
        storage=db_app.state.storage_backend,
        embedding_provider=db_app.state.embedding_provider,
        extractor_registry=default_extractor_registry(),
        job_id=bad_job_id,
        organization_id=org_id,
        user_id=user_id,
    )
    assert outcome.status == "failed"
    assert outcome.retryable is False
    assert outcome.error_code == "extraction_failed"

    # Broker failure during enqueue returns 503 and marks the job failed.
    fake_ingestion_dispatcher.fail_with = ConnectionError("Redis unreachable")
    outage_resp = await db_client.post(
        f"/api/v1/documents/{bad_doc_id}/ingest/async",
        headers=headers,
    )
    assert outage_resp.status_code == 503

    doc_jobs = await db_client.get(f"/api/v1/documents/{bad_doc_id}/jobs", headers=headers)
    assert doc_jobs.status_code == 200
    assert any(item["error_code"] == "broker_unavailable" for item in doc_jobs.json())
