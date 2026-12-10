"""Document upload, sync/async ingestion, chunk inspection, and deletion endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.metrics import MetricsCollector
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.ingestion.models import DocumentStatus
from app.ingestion.schemas import (
    DocumentChunkResponse,
    DocumentDeletionResponse,
    DocumentResponse,
    IngestionJobResponse,
)
from app.ingestion.service import DocumentService
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.workers.dispatcher import IngestionJobDispatcher

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_SIZE = 1024 * 1024


async def _read_bounded_upload(upload: UploadFile, max_size_bytes: int) -> bytes:
    """Read uploaded stream incrementally and abort early if size limit is exceeded."""
    buffer = bytearray()
    while True:
        chunk = await upload.read(_READ_CHUNK_SIZE)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_size_bytes:
            raise AppError(
                f"File size exceeds maximum limit of {max_size_bytes} bytes.",
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                error_code="file_too_large",
            )
    return bytes(buffer)


def _build_document_service(
    request: Request,
    tenant: TenantContext,
    session: AsyncSession,
) -> DocumentService:
    settings: Settings = request.app.state.settings
    storage: StorageBackend = request.app.state.storage_backend
    embedding_provider: EmbeddingProvider = request.app.state.embedding_provider
    job_dispatcher: IngestionJobDispatcher = request.app.state.ingestion_dispatcher
    metrics: MetricsCollector = request.app.state.metrics
    return DocumentService(
        session=session,
        tenant=tenant,
        storage=storage,
        settings=settings,
        embedding_provider=embedding_provider,
        job_dispatcher=job_dispatcher,
        metrics=metrics,
    )


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_WRITE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentResponse:
    """Validate, deduplicate, and store an uploaded enterprise document."""
    settings: Settings = request.app.state.settings
    try:
        data = await _read_bounded_upload(file, settings.max_upload_size_bytes)
    finally:
        await file.close()

    service = _build_document_service(request, tenant, session)
    return await service.upload_document(raw_filename=file.filename, data=data)


@router.post(
    "/{document_id}/ingest",
    response_model=DocumentResponse,
    summary="Extract, chunk, and embed an uploaded document synchronously",
)
async def ingest_document(
    request: Request,
    document_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_WRITE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentResponse:
    """Run the idempotent ingestion pipeline synchronously and persist embeddings."""
    service = _build_document_service(request, tenant, session)
    return await service.ingest_document(document_id)


@router.post(
    "/{document_id}/ingest/async",
    response_model=IngestionJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue asynchronous background ingestion via Celery",
)
async def enqueue_document_ingestion(
    request: Request,
    document_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_WRITE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> IngestionJobResponse:
    """Schedule background document ingestion on the Celery worker queue."""
    service = _build_document_service(request, tenant, session)
    return await service.enqueue_ingestion(document_id)


@router.get(
    "/{document_id}/jobs",
    response_model=list[IngestionJobResponse],
    summary="List background ingestion jobs for one document",
)
async def list_document_jobs(
    request: Request,
    document_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[IngestionJobResponse]:
    """Return asynchronous ingestion job history for one document."""
    service = _build_document_service(request, tenant, session)
    return await service.list_document_jobs(document_id, limit=limit, offset=offset)


@router.get(
    "",
    response_model=list[DocumentResponse],
    summary="List organization documents",
)
async def list_documents(
    request: Request,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> list[DocumentResponse]:
    """List documents owned by the caller's active organization."""
    service = _build_document_service(request, tenant, session)
    return await service.list_documents(
        limit=limit,
        offset=offset,
        status_filter=status_filter,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document status and metadata",
)
async def get_document(
    request: Request,
    document_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentResponse:
    """Return metadata and per-stage ingestion status for one document."""
    service = _build_document_service(request, tenant, session)
    return await service.get_document(document_id)


@router.get(
    "/{document_id}/chunks",
    response_model=list[DocumentChunkResponse],
    summary="List persisted chunks for a document",
)
async def list_document_chunks(
    request: Request,
    document_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DocumentChunkResponse]:
    """Return ordered chunks with page/section citation coordinates for one document."""
    service = _build_document_service(request, tenant, session)
    return await service.list_document_chunks(document_id, limit=limit, offset=offset)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeletionResponse,
    summary="Delete a document and all derived data",
)
async def delete_document(
    request: Request,
    document_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_DELETE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentDeletionResponse:
    """Delete a document, its chunks, embeddings, jobs, and raw binary file."""
    service = _build_document_service(request, tenant, session)
    return await service.delete_document(document_id)
