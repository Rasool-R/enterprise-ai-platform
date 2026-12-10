"""Asynchronous document ingestion worker execution with retry backoff and RLS enforcement."""

import asyncio
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.roles import OrganizationRole
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, NotFoundError, ServiceUnavailableError
from app.core.logging import configure_logging
from app.core.metrics import MetricsCollector
from app.db.session import create_db_engine, create_session_factory
from app.db.tenant import TenantContext, apply_rls_tenant_context
from app.ingestion.extractors import ExtractorRegistry, build_extractor_registry
from app.ingestion.models import IngestionJobStatus
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.repository import IngestionJobRepository
from app.llm.embeddings import EmbeddingProvider, build_embedding_provider
from app.storage.base import StorageBackend
from app.storage.local import LocalStorageBackend
from app.tenants.audit import AuditService
from app.workers.celery_app import celery_app

logger = structlog.get_logger("app.workers.ingestion")

_SYSTEM_ACTOR_ID = uuid.UUID("00000000-0000-0000-0000-000000000000")


@dataclass(frozen=True, slots=True)
class IngestionJobOutcome:
    """Structured outcome returned by one worker attempt of an ingestion job."""

    job_id: str
    document_id: str
    status: str
    attempt_count: int
    retryable: bool = False
    countdown_seconds: int = 0
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome to a JSON-compatible dictionary for Celery result backend."""
        return {
            "job_id": self.job_id,
            "document_id": self.document_id,
            "status": self.status,
            "attempt_count": self.attempt_count,
            "retryable": self.retryable,
            "countdown_seconds": self.countdown_seconds,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def is_retryable_ingestion_error(exc: Exception) -> bool:
    """Classify transient infrastructure failures as retryable and validation errors as terminal."""
    if isinstance(exc, NotFoundError):
        return False
    if isinstance(exc, ServiceUnavailableError):
        return True
    if isinstance(exc, AppError):
        return exc.status_code >= 500
    return isinstance(exc, TimeoutError | ConnectionError | OSError)


def compute_backoff_seconds(
    attempt_count: int,
    *,
    base_seconds: int = 10,
    max_seconds: int = 300,
) -> int:
    """Compute bounded exponential retry delay in seconds."""
    exponent = max(0, attempt_count - 1)
    delay = base_seconds * (2**exponent)
    return int(min(max_seconds, delay))


async def execute_ingestion_job(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    storage: StorageBackend,
    embedding_provider: EmbeddingProvider,
    extractor_registry: ExtractorRegistry,
    job_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID | None = None,
    metrics: MetricsCollector | None = None,
) -> IngestionJobOutcome:
    """Execute one tenant-isolated attempt of a persisted document ingestion job."""
    started = time.perf_counter()
    tenant = TenantContext(
        user_id=user_id or _SYSTEM_ACTOR_ID,
        organization_id=organization_id,
        role=OrganizationRole.ADMIN,
    )

    # 1. Load job and transition to running.
    async with session_factory() as session:
        await apply_rls_tenant_context(session, organization_id)
        job_repo = IngestionJobRepository(session=session, tenant=tenant)
        job = await job_repo.get_by_id(job_id)
        if job is None:
            return IngestionJobOutcome(
                job_id=str(job_id),
                document_id="",
                status=IngestionJobStatus.FAILED.value,
                attempt_count=0,
                retryable=False,
                error_code="job_not_found",
                error_message="Ingestion job record was not found.",
            )

        document_id = job.document_id
        if job.status == IngestionJobStatus.SUCCEEDED.value:
            return IngestionJobOutcome(
                job_id=str(job.id),
                document_id=str(document_id),
                status=IngestionJobStatus.SUCCEEDED.value,
                attempt_count=job.attempt_count,
                retryable=False,
            )

        job.status = IngestionJobStatus.RUNNING.value
        job.attempt_count += 1
        if job.started_at is None:
            job.started_at = datetime.now(tz=UTC)
        job.error_code = None
        job.error_message = None
        attempt_count = job.attempt_count
        max_retries = job.max_retries
        await session.commit()

    # 2. Run idempotent ingestion pipeline inside an isolated RLS-bound transaction.
    try:
        async with session_factory() as session:
            await apply_rls_tenant_context(session, organization_id)
            pipeline = IngestionPipeline(
                session=session,
                tenant=tenant,
                storage=storage,
                embedding_provider=embedding_provider,
                extractor_registry=extractor_registry,
            )
            document = await pipeline.ingest_document(document_id)

            # Re-apply RLS after pipeline commit before updating the job record.
            await apply_rls_tenant_context(session, organization_id)
            job_repo = IngestionJobRepository(session=session, tenant=tenant)
            audit = AuditService(session=session, tenant=tenant)
            job = await job_repo.get_by_id(job_id)
            if job is not None:
                job.status = IngestionJobStatus.SUCCEEDED.value
                job.completed_at = datetime.now(tz=UTC)
                job.result_summary = {
                    "document_status": document.status,
                    "chunk_count": document.doc_metadata.get("chunk_count", 0),
                    "active_embedding": document.doc_metadata.get("active_embedding"),
                }
                audit.record(
                    action="ingestion_job.succeeded",
                    resource_type="ingestion_job",
                    resource_id=job.id,
                    details={
                        "document_id": str(document_id),
                        "attempt_count": attempt_count,
                    },
                )
                await session.commit()

        duration = time.perf_counter() - started
        if metrics is not None:
            metrics.record_background_job(
                job_type="document_ingestion",
                status=IngestionJobStatus.SUCCEEDED.value,
                duration_seconds=duration,
            )
        logger.info(
            "ingestion_job_succeeded",
            job_id=str(job_id),
            document_id=str(document_id),
            attempt_count=attempt_count,
            duration_ms=round(duration * 1000.0, 2),
        )
        return IngestionJobOutcome(
            job_id=str(job_id),
            document_id=str(document_id),
            status=IngestionJobStatus.SUCCEEDED.value,
            attempt_count=attempt_count,
            retryable=False,
        )
    except Exception as exc:
        retryable = is_retryable_ingestion_error(exc) and attempt_count <= max_retries
        countdown = (
            compute_backoff_seconds(
                attempt_count,
                base_seconds=settings.celery_retry_backoff_seconds,
            )
            if retryable
            else 0
        )
        error_code = exc.error_code if isinstance(exc, AppError) else type(exc).__name__
        error_message = (exc.message if isinstance(exc, AppError) else str(exc))[:1000]
        next_status = (
            IngestionJobStatus.RETRYING.value if retryable else IngestionJobStatus.FAILED.value
        )

        async with session_factory() as session:
            await apply_rls_tenant_context(session, organization_id)
            job_repo = IngestionJobRepository(session=session, tenant=tenant)
            audit = AuditService(session=session, tenant=tenant)
            job = await job_repo.get_by_id(job_id)
            if job is not None:
                job.status = next_status
                job.error_code = error_code[:64]
                job.error_message = error_message
                if not retryable:
                    job.completed_at = datetime.now(tz=UTC)
                audit.record(
                    action=f"ingestion_job.{next_status}",
                    resource_type="ingestion_job",
                    resource_id=job.id,
                    details={
                        "document_id": str(document_id),
                        "attempt_count": attempt_count,
                        "error_code": error_code[:64],
                        "retryable": retryable,
                        "countdown_seconds": countdown,
                    },
                )
                await session.commit()

        duration = time.perf_counter() - started
        if metrics is not None:
            metrics.record_background_job(
                job_type="document_ingestion",
                status=next_status,
                duration_seconds=duration,
            )
        logger.warning(
            "ingestion_job_attempt_failed",
            job_id=str(job_id),
            document_id=str(document_id),
            attempt_count=attempt_count,
            next_status=next_status,
            error_code=error_code,
            countdown_seconds=countdown,
        )
        return IngestionJobOutcome(
            job_id=str(job_id),
            document_id=str(document_id),
            status=next_status,
            attempt_count=attempt_count,
            retryable=retryable,
            countdown_seconds=countdown,
            error_code=error_code,
            error_message=error_message,
        )


async def _run_job_with_fresh_resources(
    *,
    job_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID | None,
) -> IngestionJobOutcome:
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    storage = LocalStorageBackend(settings.storage_local_root)
    embeddings = build_embedding_provider(settings)
    extractors = build_extractor_registry(settings)
    try:
        return await execute_ingestion_job(
            session_factory=session_factory,
            settings=settings,
            storage=storage,
            embedding_provider=embeddings,
            extractor_registry=extractors,
            job_id=job_id,
            organization_id=organization_id,
            user_id=user_id,
        )
    finally:
        await engine.dispose()


def _run_ingest_document_task(
    self: Any,
    *,
    job_id: str,
    organization_id: str,
    document_id: str,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Celery task entrypoint bridging sync worker execution to the async ingestion runner."""
    _ = document_id
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    outcome = asyncio.run(
        _run_job_with_fresh_resources(
            job_id=uuid.UUID(job_id),
            organization_id=uuid.UUID(organization_id),
            user_id=uuid.UUID(user_id) if user_id else None,
        )
    )
    if outcome.retryable:
        raise self.retry(
            countdown=outcome.countdown_seconds,
            exc=RuntimeError(outcome.error_message or "Transient ingestion failure."),
        )
    return outcome.to_dict()


ingest_document_task: Any = celery_app.task(
    bind=True,
    name="ingestion.ingest_document",
    max_retries=None,
)(_run_ingest_document_task)
