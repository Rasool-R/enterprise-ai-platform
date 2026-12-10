"""Dispatcher protocol and Celery implementation for enqueueing background jobs."""

import uuid
from typing import Protocol

from app.workers.tasks import ingest_document_task


class IngestionJobDispatcher(Protocol):
    """Abstract interface decoupling HTTP endpoints from the Celery broker."""

    def enqueue_document_ingestion(
        self,
        *,
        job_id: uuid.UUID,
        organization_id: uuid.UUID,
        document_id: uuid.UUID,
        user_id: uuid.UUID | None,
    ) -> str:
        """Schedule asynchronous document ingestion and return the broker task ID."""
        ...


class CeleryIngestionDispatcher:
    """Dispatches ingestion jobs to Redis via Celery with deterministic task IDs."""

    def enqueue_document_ingestion(
        self,
        *,
        job_id: uuid.UUID,
        organization_id: uuid.UUID,
        document_id: uuid.UUID,
        user_id: uuid.UUID | None,
    ) -> str:
        async_result = ingest_document_task.apply_async(
            kwargs={
                "job_id": str(job_id),
                "organization_id": str(organization_id),
                "document_id": str(document_id),
                "user_id": str(user_id) if user_id is not None else None,
            },
            task_id=str(job_id),
        )
        return str(async_result.id)
