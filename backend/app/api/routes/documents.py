"""Document upload and metadata HTTP endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.core.exceptions import AppError
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.ingestion.models import DocumentStatus
from app.ingestion.schemas import DocumentResponse
from app.ingestion.service import DocumentService
from app.storage.base import StorageBackend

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
    return DocumentService(
        session=session,
        tenant=tenant,
        storage=storage,
        settings=settings,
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
