"""Tenant-scoped repositories for workflow runs and HITL approval requests."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext
from app.workflows.models import ApprovalRequest, ApprovalStatus, WorkflowRun, WorkflowStatus


class WorkflowRunRepository(TenantScopedRepository[WorkflowRun]):
    """Repository enforcing organization isolation on workflow runs."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=WorkflowRun)

    async def get_by_idempotency_key(self, idempotency_key: str) -> WorkflowRun | None:
        """Return an existing run matching idempotency_key in the active organization."""
        stmt = self._base_query().where(WorkflowRun.idempotency_key == idempotency_key).limit(1)
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def list_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: WorkflowStatus | None = None,
    ) -> list[WorkflowRun]:
        """List workflow runs in the active organization."""
        stmt = self._base_query()
        if status_filter is not None:
            stmt = stmt.where(WorkflowRun.status == status_filter.value)
        stmt = stmt.order_by(WorkflowRun.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.scalars(stmt)
        return list(result.all())


class ApprovalRequestRepository(TenantScopedRepository[ApprovalRequest]):
    """Repository enforcing organization isolation on HITL approval requests."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=ApprovalRequest)

    async def list_approvals(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: ApprovalStatus | None = None,
        workflow_run_id: uuid.UUID | None = None,
    ) -> list[ApprovalRequest]:
        """List approval requests for the active tenant with optional filters."""
        stmt = self._base_query()
        if status_filter is not None:
            stmt = stmt.where(ApprovalRequest.status == status_filter.value)
        if workflow_run_id is not None:
            stmt = stmt.where(ApprovalRequest.workflow_run_id == workflow_run_id)
        stmt = stmt.order_by(ApprovalRequest.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.scalars(stmt)
        return list(result.all())

    async def get_pending_for_run(self, workflow_run_id: uuid.UUID) -> ApprovalRequest | None:
        """Return the active pending approval request for a paused workflow run, if any."""
        stmt = (
            self._base_query()
            .where(
                ApprovalRequest.workflow_run_id == workflow_run_id,
                ApprovalRequest.status == ApprovalStatus.PENDING.value,
            )
            .order_by(ApprovalRequest.created_at.desc())
            .limit(1)
        )
        result = await self._session.scalars(stmt)
        return result.one_or_none()
