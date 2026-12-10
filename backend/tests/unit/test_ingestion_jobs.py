"""Unit tests for Celery worker config, retry backoff, job metrics, and RBAC."""

import uuid
from collections.abc import AsyncIterator
from typing import cast

from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.core.exceptions import AppError, NotFoundError, ServiceUnavailableError
from app.core.metrics import MetricsCollector
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.workers.celery_app import create_celery_app
from app.workers.tasks import compute_backoff_seconds, is_retryable_ingestion_error
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def test_celery_app_configures_reliable_json_worker_defaults(
    test_settings: Settings,
) -> None:
    celery = create_celery_app(test_settings)
    assert celery.conf.broker_url == test_settings.redis_url
    assert celery.conf.result_backend == test_settings.redis_url
    assert celery.conf.task_serializer == "json"
    assert celery.conf.task_acks_late is True
    assert celery.conf.worker_prefetch_multiplier == 1
    assert celery.conf.task_soft_time_limit == 300


def test_retry_classification_and_exponential_backoff() -> None:
    assert is_retryable_ingestion_error(ServiceUnavailableError("provider down")) is True
    assert is_retryable_ingestion_error(TimeoutError("timed out")) is True
    assert is_retryable_ingestion_error(ConnectionError("reset")) is True
    assert is_retryable_ingestion_error(AppError("server err", status_code=502)) is True

    assert is_retryable_ingestion_error(NotFoundError("missing doc")) is False
    assert is_retryable_ingestion_error(AppError("bad pdf", status_code=422)) is False
    assert is_retryable_ingestion_error(ValueError("unexpected value")) is False

    assert compute_backoff_seconds(1, base_seconds=10, max_seconds=60) == 10
    assert compute_backoff_seconds(2, base_seconds=10, max_seconds=60) == 20
    assert compute_backoff_seconds(3, base_seconds=10, max_seconds=60) == 40
    assert compute_backoff_seconds(5, base_seconds=10, max_seconds=60) == 60


def test_metrics_collector_tracks_background_job_transitions() -> None:
    metrics = MetricsCollector()
    metrics.record_background_job(job_type="document_ingestion", status="queued")
    metrics.record_background_job(
        job_type="document_ingestion",
        status="succeeded",
        duration_seconds=1.25,
    )

    rendered_bytes, _ = metrics.render()
    rendered = rendered_bytes.decode("utf-8")
    assert 'background_jobs_total{job_type="document_ingestion",status="queued"} 1.0' in rendered
    assert 'background_jobs_total{job_type="document_ingestion",status="succeeded"} 1.0' in rendered
    assert "background_job_duration_seconds_count" in rendered


async def test_async_ingest_route_enforces_write_permission(app: FastAPI) -> None:
    doc_id = uuid.uuid4()
    viewer_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )

    async def _viewer() -> TenantContext:
        return viewer_ctx

    async def _noop_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, object())

    app.dependency_overrides[get_tenant_context] = _viewer
    app.dependency_overrides[get_db_session] = _noop_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(f"/api/v1/documents/{doc_id}/ingest/async")
        assert resp.status_code == 403
        assert resp.json()["error_code"] == "forbidden"
