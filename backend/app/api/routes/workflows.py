"""Agent workflow execution, inspection, and cancellation HTTP endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.core.tracing import LLMTracer
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.tools.registry import ToolRegistry
from app.workflows.models import WorkflowStatus
from app.workflows.schemas import (
    ApprovalDecisionRequest,
    WorkflowRunCreateRequest,
    WorkflowRunResponse,
)
from app.workflows.service import WorkflowService

router = APIRouter(prefix="/workflows", tags=["workflows"])


def _build_workflow_service(
    request: Request,
    tenant: TenantContext,
    session: AsyncSession,
) -> WorkflowService:
    settings: Settings = request.app.state.settings
    embedding_provider: EmbeddingProvider = request.app.state.embedding_provider
    llm_provider: LLMProvider = request.app.state.llm_provider
    storage: StorageBackend = request.app.state.storage_backend
    tool_registry: ToolRegistry = request.app.state.tool_registry
    metrics: MetricsCollector = request.app.state.metrics
    tracer: LLMTracer | None = getattr(request.app.state, "tracer", None)
    return WorkflowService(
        session=session,
        tenant=tenant,
        settings=settings,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        storage=storage,
        tool_registry=tool_registry,
        metrics=metrics,
        tracer=tracer,
    )


@router.post(
    "/runs",
    response_model=WorkflowRunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a LangGraph agent workflow run",
)
async def create_workflow_run(
    request: Request,
    payload: WorkflowRunCreateRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_RUN))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> WorkflowRunResponse:
    """Execute a tenant-scoped agent workflow; pauses if a high-impact tool is proposed."""
    service = _build_workflow_service(request, tenant, session)
    return await service.start_run(payload)


@router.get(
    "/runs",
    response_model=list[WorkflowRunResponse],
    summary="List organization workflow runs",
)
async def list_workflow_runs(
    request: Request,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[WorkflowStatus | None, Query(alias="status")] = None,
) -> list[WorkflowRunResponse]:
    """List agent workflow runs scoped to the caller's active organization."""
    service = _build_workflow_service(request, tenant, session)
    return await service.list_runs(limit=limit, offset=offset, status_filter=status_filter)


@router.get(
    "/runs/{run_id}",
    response_model=WorkflowRunResponse,
    summary="Get one workflow run with trace and pending approval",
)
async def get_workflow_run(
    request: Request,
    run_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> WorkflowRunResponse:
    """Return status, step trace, usage summary, and pending approval for one run."""
    service = _build_workflow_service(request, tenant, session)
    return await service.get_run(run_id)


@router.post(
    "/runs/{run_id}/cancel",
    response_model=WorkflowRunResponse,
    summary="Cancel an active or paused workflow run",
)
async def cancel_workflow_run(
    request: Request,
    run_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_RUN))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    payload: ApprovalDecisionRequest | None = None,
) -> WorkflowRunResponse:
    """Cancel a workflow run and invalidate any pending HITL approval request."""
    service = _build_workflow_service(request, tenant, session)
    return await service.cancel_run(run_id, payload or ApprovalDecisionRequest())
