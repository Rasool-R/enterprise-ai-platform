"""MCP-compatible tool discovery, execution audit log, and guarded execution endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_tenant_context, require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.tools.base import ToolExecutionContext, ToolRiskLevel
from app.tools.models import ToolExecutionStatus
from app.tools.registry import ToolRegistry
from app.tools.repository import ToolExecutionRepository
from app.tools.schemas import (
    ToolDescriptorResponse,
    ToolExecuteRequest,
    ToolExecuteResponse,
    ToolExecutionResponse,
)

router = APIRouter(prefix="/tools", tags=["tools"])


@router.get(
    "",
    response_model=list[ToolDescriptorResponse],
    summary="List available enterprise tools (MCP schema)",
)
async def list_tools(
    request: Request,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_READ))],
) -> list[ToolDescriptorResponse]:
    """Return MCP-compatible descriptors for tools permitted by role and allowlists."""
    registry: ToolRegistry = request.app.state.tool_registry
    schemas = registry.list_mcp_schemas(tenant=tenant)
    return [ToolDescriptorResponse.model_validate(item) for item in schemas]


@router.get(
    "/executions",
    response_model=list[ToolExecutionResponse],
    summary="List tenant-scoped tool execution audit records",
)
async def list_tool_executions(
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.WORKFLOWS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    tool_name: Annotated[str | None, Query()] = None,
    status_filter: Annotated[ToolExecutionStatus | None, Query(alias="status")] = None,
    workflow_run_id: Annotated[uuid.UUID | None, Query()] = None,
) -> list[ToolExecutionResponse]:
    """Return content-free execution audit logs for tools invoked in the active organization."""
    repo = ToolExecutionRepository(session=session, tenant=tenant)
    records = await repo.list_executions(
        limit=limit,
        offset=offset,
        tool_name=tool_name,
        status_filter=status_filter,
        workflow_run_id=workflow_run_id,
    )
    return [
        ToolExecutionResponse(
            id=item.id,
            organization_id=item.organization_id,
            workflow_run_id=item.workflow_run_id,
            approval_request_id=item.approval_request_id,
            actor_user_id=item.actor_user_id,
            tool_name=item.tool_name,
            risk_level=ToolRiskLevel(item.risk_level),
            status=ToolExecutionStatus(item.status),
            approved=item.approved,
            payload_hash=item.payload_hash,
            duration_ms=item.duration_ms,
            error_code=item.error_code,
            error_message=item.error_message,
            created_at=item.created_at,
        )
        for item in records
    ]


@router.post(
    "/{tool_name}/execute",
    response_model=ToolExecuteResponse,
    summary="Execute a read-only tool or check approval requirements",
)
async def execute_tool(
    request: Request,
    tool_name: str,
    payload: ToolExecuteRequest,
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ToolExecuteResponse:
    """Invoke a registered tool; approval-gated tools never execute without HITL approval."""
    registry: ToolRegistry = request.app.state.tool_registry
    settings: Settings = request.app.state.settings
    embedding_provider: EmbeddingProvider = request.app.state.embedding_provider
    llm_provider: LLMProvider = request.app.state.llm_provider
    storage: StorageBackend = request.app.state.storage_backend

    ctx = ToolExecutionContext(
        tenant=tenant,
        session=session,
        settings=settings,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        storage=storage,
        approved=False,
        record_execution=True,
    )
    result = await registry.execute(tool_name, payload.arguments, ctx)
    await session.commit()
    return ToolExecuteResponse(
        tool_name=result.tool_name,
        success=result.success,
        requires_approval=result.requires_approval,
        output=result.output,
        error=result.error,
        duration_ms=result.duration_ms,
    )
