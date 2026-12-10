"""Document upload, sync/async ingestion, chunk listing, job tracking, and deletion service."""

import uuid
from datetime import UTC, datetime

from fastapi import status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import AppError, NotFoundError, ServiceUnavailableError
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext, apply_rls_tenant_context
from app.ingestion.extractors import ExtractorRegistry, build_extractor_registry
from app.ingestion.models import (
    Document,
    DocumentChunk,
    DocumentStage,
    DocumentStatus,
    IngestionJob,
    IngestionJobStatus,
)
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.repository import (
    DocumentChunkRepository,
    DocumentRepository,
    IngestionJobRepository,
)
from app.ingestion.schemas import (
    DocumentChunkResponse,
    DocumentDeletionResponse,
    DocumentResponse,
    IngestionJobResponse,
)
from app.ingestion.validation import DocumentType, validate_and_detect_upload
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend, build_storage_key
from app.tenants.audit import AuditService
from app.workers.dispatcher import IngestionJobDispatcher


def _to_document_response(doc: Document) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        organization_id=doc.organization_id,
        uploaded_by_user_id=doc.uploaded_by_user_id,
        filename=doc.filename,
        content_type=doc.content_type,
        document_type=DocumentType(doc.document_type),
        size_bytes=doc.size_bytes,
        content_sha256=doc.content_sha256,
        status=DocumentStatus(doc.status),
        current_stage=DocumentStage(doc.current_stage),
        stage_statuses=doc.stage_statuses,
        doc_metadata=doc.doc_metadata,
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _to_chunk_response(chunk: DocumentChunk) -> DocumentChunkResponse:
    return DocumentChunkResponse(
        id=chunk.id,
        document_id=chunk.document_id,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        page_number=chunk.page_number,
        section_title=chunk.section_title,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        token_estimate=chunk.token_estimate,
        language=chunk.language,
    )


def _to_job_response(job: IngestionJob) -> IngestionJobResponse:
    return IngestionJobResponse(
        id=job.id,
        organization_id=job.organization_id,
        document_id=job.document_id,
        requested_by_user_id=job.requested_by_user_id,
        celery_task_id=job.celery_task_id,
        status=IngestionJobStatus(job.status),
        attempt_count=job.attempt_count,
        max_retries=job.max_retries,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_code=job.error_code,
        error_message=job.error_message,
        result_summary=dict(job.result_summary),
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


class DocumentService:
    """Tenant-scoped document upload, sync/async ingestion, job tracking, and deletion service."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        tenant: TenantContext,
        storage: StorageBackend,
        settings: Settings,
        embedding_provider: EmbeddingProvider | None = None,
        extractor_registry: ExtractorRegistry | None = None,
        job_dispatcher: IngestionJobDispatcher | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._storage = storage
        self._settings = settings
        self._embedding_provider = embedding_provider
        self._extractor_registry = extractor_registry or build_extractor_registry(settings)
        self._dispatcher = job_dispatcher
        self._metrics = metrics
        self._repo = DocumentRepository(session=session, tenant=tenant)
        self._chunk_repo = DocumentChunkRepository(session=session, tenant=tenant)
        self._job_repo = IngestionJobRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    async def upload_document(
        self,
        *,
        raw_filename: str | None,
        data: bytes,
    ) -> DocumentResponse:
        """Validate, deduplicate, persist binary file, and create a document record."""
        validated = validate_and_detect_upload(
            raw_filename=raw_filename,
            data=data,
            max_size_bytes=self._settings.max_upload_size_bytes,
        )

        existing = await self._repo.get_by_content_hash(validated.content_sha256)
        if existing is not None:
            raise AppError(
                "A document with identical content already exists in this organization.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="duplicate_document",
                details={"existing_document_id": str(existing.id)},
            )

        document_id = uuid.uuid4()
        storage_key = build_storage_key(
            organization_id=self._tenant.organization_id,
            document_id=document_id,
            extension=validated.document_type.value,
        )
        self._storage.save(storage_key, data)

        now_iso = datetime.now(tz=UTC).isoformat()
        document = Document(
            id=document_id,
            organization_id=self._tenant.organization_id,
            uploaded_by_user_id=self._tenant.user_id,
            filename=validated.filename,
            content_type=validated.content_type,
            document_type=validated.document_type.value,
            size_bytes=validated.size_bytes,
            content_sha256=validated.content_sha256,
            storage_key=storage_key,
            status=DocumentStatus.UPLOADED.value,
            current_stage=DocumentStage.UPLOAD.value,
            stage_statuses={
                DocumentStage.UPLOAD.value: {
                    "status": "completed",
                    "completed_at": now_iso,
                }
            },
            doc_metadata={},
        )
        self._repo.add(document)
        self._audit.record(
            action="document.uploaded",
            resource_type="document",
            resource_id=document_id,
            details={
                "filename": validated.filename,
                "document_type": validated.document_type.value,
                "size_bytes": validated.size_bytes,
                "content_sha256": validated.content_sha256,
            },
        )

        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            self._storage.delete(storage_key)
            raise AppError(
                "A document with identical content already exists in this organization.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="duplicate_document",
            ) from exc
        except Exception:
            await self._session.rollback()
            self._storage.delete(storage_key)
            raise

        await self._session.refresh(document)
        return _to_document_response(document)

    async def ingest_document(self, document_id: uuid.UUID) -> DocumentResponse:
        """Execute extraction, chunking, and pgvector embedding synchronously."""
        if self._embedding_provider is None:
            raise AppError(
                "Embedding provider is not configured on this service.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                error_code="service_unavailable",
            )
        pipeline = IngestionPipeline(
            session=self._session,
            tenant=self._tenant,
            storage=self._storage,
            embedding_provider=self._embedding_provider,
            extractor_registry=self._extractor_registry,
        )
        document = await pipeline.ingest_document(document_id)
        return _to_document_response(document)

    async def enqueue_ingestion(self, document_id: uuid.UUID) -> IngestionJobResponse:
        """Schedule asynchronous ingestion via Celery, returning any active job idempotently."""
        if self._dispatcher is None:
            raise ServiceUnavailableError("Background job dispatcher is not configured.")

        doc = await self._repo.get_by_id(document_id)
        if doc is None:
            raise NotFoundError("Document not found.")

        active_job = await self._job_repo.get_active_for_document(document_id)
        if active_job is not None:
            return _to_job_response(active_job)

        job_id = uuid.uuid4()
        job = IngestionJob(
            id=job_id,
            organization_id=self._tenant.organization_id,
            document_id=document_id,
            requested_by_user_id=self._tenant.user_id,
            celery_task_id=str(job_id),
            status=IngestionJobStatus.QUEUED.value,
            attempt_count=0,
            max_retries=self._settings.celery_max_retries,
            result_summary={},
        )
        self._job_repo.add(job)
        self._audit.record(
            action="document.ingestion_queued",
            resource_type="ingestion_job",
            resource_id=job_id,
            details={"document_id": str(document_id)},
        )
        await self._session.commit()

        try:
            self._dispatcher.enqueue_document_ingestion(
                job_id=job_id,
                organization_id=self._tenant.organization_id,
                document_id=document_id,
                user_id=self._tenant.user_id,
            )
        except Exception as exc:
            await apply_rls_tenant_context(self._session, self._tenant.organization_id)
            failed_job = await self._job_repo.get_by_id(job_id)
            if failed_job is not None:
                failed_job.status = IngestionJobStatus.FAILED.value
                failed_job.error_code = "broker_unavailable"
                failed_job.error_message = "Failed to enqueue document ingestion task."
                failed_job.completed_at = datetime.now(tz=UTC)
                self._audit.record(
                    action="ingestion_job.failed",
                    resource_type="ingestion_job",
                    resource_id=job_id,
                    details={
                        "document_id": str(document_id),
                        "error_code": "broker_unavailable",
                    },
                )
                await self._session.commit()
            if self._metrics is not None:
                self._metrics.record_background_job(
                    job_type="document_ingestion",
                    status=IngestionJobStatus.FAILED.value,
                )
            raise ServiceUnavailableError("Background job queue is unavailable.") from exc

        if self._metrics is not None:
            self._metrics.record_background_job(
                job_type="document_ingestion",
                status=IngestionJobStatus.QUEUED.value,
            )

        await apply_rls_tenant_context(self._session, self._tenant.organization_id)
        await self._session.refresh(job)
        return _to_job_response(job)

    async def list_document_jobs(
        self,
        document_id: uuid.UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[IngestionJobResponse]:
        """List ingestion jobs associated with one tenant-owned document."""
        doc = await self._repo.get_by_id(document_id)
        if doc is None:
            raise NotFoundError("Document not found.")
        jobs = await self._job_repo.list_for_document(document_id, limit=limit, offset=offset)
        return [_to_job_response(job) for job in jobs]

    async def list_ingestion_jobs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: IngestionJobStatus | None = None,
    ) -> list[IngestionJobResponse]:
        """List asynchronous ingestion jobs belonging to the active tenant."""
        jobs = await self._job_repo.list_jobs(
            limit=limit,
            offset=offset,
            status_filter=status_filter,
        )
        return [_to_job_response(job) for job in jobs]

    async def get_ingestion_job(self, job_id: uuid.UUID) -> IngestionJobResponse:
        """Fetch one asynchronous ingestion job within the active tenant scope."""
        job = await self._job_repo.get_by_id(job_id)
        if job is None:
            raise NotFoundError("Ingestion job not found.")
        return _to_job_response(job)

    async def list_documents(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: DocumentStatus | None = None,
    ) -> list[DocumentResponse]:
        """List documents belonging to the active tenant."""
        docs = await self._repo.list_documents(
            limit=limit,
            offset=offset,
            status_filter=status_filter,
        )
        return [_to_document_response(doc) for doc in docs]

    async def get_document(self, document_id: uuid.UUID) -> DocumentResponse:
        """Fetch a single document by ID within the active tenant scope."""
        doc = await self._repo.get_by_id(document_id)
        if doc is None:
            raise NotFoundError("Document not found.")
        return _to_document_response(doc)

    async def list_document_chunks(
        self,
        document_id: uuid.UUID,
        *,
        limit: int = 200,
        offset: int = 0,
    ) -> list[DocumentChunkResponse]:
        """Return ordered chunks with citation offsets for a tenant-owned document."""
        doc = await self._repo.get_by_id(document_id)
        if doc is None:
            raise NotFoundError("Document not found.")
        chunks = await self._chunk_repo.list_for_document(
            document_id,
            limit=limit,
            offset=offset,
        )
        return [_to_chunk_response(chunk) for chunk in chunks]

    async def delete_document(self, document_id: uuid.UUID) -> DocumentDeletionResponse:
        """Completely delete a document, its chunks/embeddings/jobs, and raw stored binary."""
        doc = await self._repo.get_by_id(document_id)
        if doc is None:
            raise NotFoundError("Document not found.")

        storage_key = doc.storage_key
        content_sha256 = doc.content_sha256
        document_type = doc.document_type
        chunks_deleted = await self._chunk_repo.count_for_document(document_id)

        await self._session.delete(doc)
        self._audit.record(
            action="document.deleted",
            resource_type="document",
            resource_id=document_id,
            details={
                "document_type": document_type,
                "content_sha256": content_sha256,
                "chunks_deleted": chunks_deleted,
            },
        )
        await self._session.commit()

        storage_deleted = self._storage.delete(storage_key)
        return DocumentDeletionResponse(
            document_id=document_id,
            deleted=True,
            chunks_deleted=chunks_deleted,
            storage_deleted=storage_deleted,
        )
