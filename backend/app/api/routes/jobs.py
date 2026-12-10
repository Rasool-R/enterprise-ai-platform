"""Background ingestion job inspection HTTP endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.ingestion.models import IngestionJobStatus
from app.ingestion.schemas import IngestionJobResponse
from app.ingestion.service import DocumentService
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.workers.dispatcher import IngestionJobDispatcher

router = APIRouter(prefix="/jobs", tags=["jobs"])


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


@router.get(
    "",
    response_model=list[IngestionJobResponse],
    summary="List organization background ingestion jobs",
)
async def list_jobs(
    request: Request,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[IngestionJobStatus | None, Query(alias="status")] = None,
) -> list[IngestionJobResponse]:
    """List background document ingestion jobs scoped to the active organization."""
    service = _build_document_service(request, tenant, session)
    return await service.list_ingestion_jobs(
        limit=limit,
        offset=offset,
        status_filter=status_filter,
    )


@router.get(
    "/{job_id}",
    response_model=IngestionJobResponse,
    summary="Get background ingestion job status",
)
async def get_job(
    request: Request,
    job_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.DOCUMENTS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> IngestionJobResponse:
    """Return current status, attempt count, and outcome summary for one job."""
    service = _build_document_service(request, tenant, session)
    return await service.get_ingestion_job(job_id)
