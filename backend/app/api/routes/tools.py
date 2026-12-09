"""MCP-compatible tool discovery and guarded execution endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_tenant_context, require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.tools.base import ToolExecutionContext
from app.tools.registry import ToolRegistry
from app.tools.schemas import (
    ToolDescriptorResponse,
    ToolExecuteRequest,
    ToolExecuteResponse,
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
    """Return MCP-compatible descriptors for tools accessible to the caller's role."""
    registry: ToolRegistry = request.app.state.tool_registry
    schemas = registry.list_mcp_schemas(tenant=tenant)
    return [ToolDescriptorResponse.model_validate(item) for item in schemas]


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
    )
    result = await registry.execute(tool_name, payload.arguments, ctx)
    return ToolExecuteResponse(
        tool_name=result.tool_name,
        success=result.success,
        requires_approval=result.requires_approval,
        output=result.output,
        error=result.error,
    )
