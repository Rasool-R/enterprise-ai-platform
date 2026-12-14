"""Tenant-scoped repository for inspecting recorded tool execution logs."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext
from app.tools.models import ToolExecution, ToolExecutionStatus


class ToolExecutionRepository(TenantScopedRepository[ToolExecution]):
    """Repository enforcing organization isolation on tool execution logs."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=ToolExecution)

    async def list_executions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        tool_name: str | None = None,
        status_filter: ToolExecutionStatus | None = None,
        workflow_run_id: uuid.UUID | None = None,
    ) -> list[ToolExecution]:
        """List tool execution records scoped to the active organization."""
        stmt = self._base_query()
        if tool_name is not None:
            stmt = stmt.where(ToolExecution.tool_name == tool_name)
        if status_filter is not None:
            stmt = stmt.where(ToolExecution.status == status_filter.value)
        if workflow_run_id is not None:
            stmt = stmt.where(ToolExecution.workflow_run_id == workflow_run_id)
        stmt = stmt.order_by(ToolExecution.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.scalars(stmt)
        return list(result.all())
