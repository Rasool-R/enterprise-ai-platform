"""Human-in-the-Loop (HITL) approval review, decision, and cancellation endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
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
from app.workflows.models import ApprovalStatus
from app.workflows.schemas import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalRequestResponse,
)
from app.workflows.service import WorkflowService

router = APIRouter(prefix="/approvals", tags=["approvals"])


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


@router.get(
    "",
    response_model=list[ApprovalRequestResponse],
    summary="List organization HITL approval requests",
)
async def list_approvals(
    request: Request,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.APPROVALS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[ApprovalStatus | None, Query(alias="status")] = None,
    workflow_run_id: Annotated[uuid.UUID | None, Query()] = None,
) -> list[ApprovalRequestResponse]:
    """List approval requests belonging to the caller's active organization."""
    service = _build_workflow_service(request, tenant, session)
    return await service.list_approvals(
        limit=limit,
        offset=offset,
        status_filter=status_filter,
        workflow_run_id=workflow_run_id,
    )


@router.get(
    "/{approval_id}",
    response_model=ApprovalRequestResponse,
    summary="Get one HITL approval request",
)
async def get_approval(
    request: Request,
    approval_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.APPROVALS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ApprovalRequestResponse:
    """Fetch a single HITL approval request within the active organization."""
    service = _build_workflow_service(request, tenant, session)
    return await service.get_approval(approval_id)


@router.post(
    "/{approval_id}/approve",
    response_model=ApprovalDecisionResponse,
    summary="Approve a pending tool call and resume the workflow",
)
async def approve_request(
    request: Request,
    approval_id: uuid.UUID,
    tenant: Annotated[
        TenantContext,
        Depends(require_permission(Permission.APPROVALS_DECIDE, Permission.TOOLS_EXECUTE)),
    ],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    payload: ApprovalDecisionRequest | None = None,
) -> ApprovalDecisionResponse:
    """Verify payload hash and expiry, execute the paused tool call, and resume LangGraph."""
    service = _build_workflow_service(request, tenant, session)
    return await service.approve_request(approval_id, payload or ApprovalDecisionRequest())


@router.post(
    "/{approval_id}/reject",
    response_model=ApprovalDecisionResponse,
    summary="Reject a pending tool call and halt the workflow",
)
async def reject_request(
    request: Request,
    approval_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.APPROVALS_DECIDE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    payload: ApprovalDecisionRequest | None = None,
) -> ApprovalDecisionResponse:
    """Deny the proposed tool call without executing side effects and mark run rejected."""
    service = _build_workflow_service(request, tenant, session)
    return await service.reject_request(approval_id, payload or ApprovalDecisionRequest())


@router.post(
    "/{approval_id}/cancel",
    response_model=ApprovalDecisionResponse,
    summary="Cancel a pending HITL approval request",
)
async def cancel_request(
    request: Request,
    approval_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_RUN))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    payload: ApprovalDecisionRequest | None = None,
) -> ApprovalDecisionResponse:
    """Cancel a pending approval request (requester or approver) with zero side effects."""
    service = _build_workflow_service(request, tenant, session)
    return await service.cancel_request(approval_id, payload or ApprovalDecisionRequest())
