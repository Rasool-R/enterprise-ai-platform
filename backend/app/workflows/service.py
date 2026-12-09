"""Workflow persistence, HITL approval decisions, and LangGraph pause/resume service."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.tenants.audit import AuditService
from app.tools.base import ToolExecutionContext, ToolRiskLevel
from app.tools.registry import ToolRegistry
from app.workflows.agent import AgentExecutionOutcome, WorkflowAgent
from app.workflows.models import ApprovalRequest, ApprovalStatus, WorkflowRun, WorkflowStatus
from app.workflows.repository import ApprovalRequestRepository, WorkflowRunRepository
from app.workflows.schemas import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalRequestResponse,
    WorkflowRunCreateRequest,
    WorkflowRunResponse,
    WorkflowStepTrace,
)


def _to_approval_response(approval: ApprovalRequest) -> ApprovalRequestResponse:
    return ApprovalRequestResponse(
        id=approval.id,
        organization_id=approval.organization_id,
        workflow_run_id=approval.workflow_run_id,
        requested_by_user_id=approval.requested_by_user_id,
        decided_by_user_id=approval.decided_by_user_id,
        tool_name=approval.tool_name,
        risk_level=ToolRiskLevel(approval.risk_level),
        tool_arguments=dict(approval.tool_arguments),
        rationale=approval.rationale,
        status=ApprovalStatus(approval.status),
        decision_comment=approval.decision_comment,
        decided_at=approval.decided_at,
        execution_result=(
            dict(approval.execution_result) if approval.execution_result is not None else None
        ),
        created_at=approval.created_at,
        updated_at=approval.updated_at,
    )


def _parse_step_traces(state_snapshot: dict[str, Any]) -> list[WorkflowStepTrace]:
    raw_obs = state_snapshot.get("observations")
    if not isinstance(raw_obs, list):
        return []
    traces: list[WorkflowStepTrace] = []
    for item in raw_obs:
        if isinstance(item, dict):
            traces.append(WorkflowStepTrace.model_validate(item))
    return traces


def _to_workflow_response(
    run: WorkflowRun,
    pending_approval: ApprovalRequest | None = None,
) -> WorkflowRunResponse:
    return WorkflowRunResponse(
        id=run.id,
        organization_id=run.organization_id,
        created_by_user_id=run.created_by_user_id,
        status=WorkflowStatus(run.status),
        goal=run.goal,
        max_steps=run.max_steps,
        current_step=run.current_step,
        final_answer=run.final_answer,
        error_message=run.error_message,
        steps=_parse_step_traces(run.state_snapshot),
        usage_summary=dict(run.usage_summary),
        pending_approval=(
            _to_approval_response(pending_approval) if pending_approval is not None else None
        ),
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


class WorkflowService:
    """Orchestrates tenant-scoped LangGraph runs, persistence, and HITL approvals."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        tenant: TenantContext,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        llm_provider: LLMProvider,
        storage: StorageBackend,
        tool_registry: ToolRegistry,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._settings = settings
        self._embeddings = embedding_provider
        self._llm = llm_provider
        self._storage = storage
        self._tools = tool_registry
        self._metrics = metrics
        self._run_repo = WorkflowRunRepository(session=session, tenant=tenant)
        self._approval_repo = ApprovalRequestRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    def _build_tool_context(self, *, approved: bool) -> ToolExecutionContext:
        return ToolExecutionContext(
            tenant=self._tenant,
            session=self._session,
            settings=self._settings,
            embedding_provider=self._embeddings,
            llm_provider=self._llm,
            storage=self._storage,
            approved=approved,
        )

    def _build_agent(self) -> WorkflowAgent:
        return WorkflowAgent(
            llm_provider=self._llm,
            tool_registry=self._tools,
            tool_context=self._build_tool_context(approved=False),
        )

    async def _apply_outcome(
        self,
        run: WorkflowRun,
        outcome: AgentExecutionOutcome,
        *,
        prior_prompt_tokens: int = 0,
        prior_completion_tokens: int = 0,
        prior_cost_usd: float = 0.0,
    ) -> ApprovalRequest | None:
        run.current_step = outcome.current_step
        run.state_snapshot = {"observations": outcome.observations}
        run.usage_summary = {
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "total_tokens": outcome.total_tokens,
            "estimated_cost_usd": outcome.estimated_cost_usd,
        }

        delta_prompt = max(0, outcome.prompt_tokens - prior_prompt_tokens)
        delta_completion = max(0, outcome.completion_tokens - prior_completion_tokens)
        delta_cost = max(0.0, round(outcome.estimated_cost_usd - prior_cost_usd, 8))

        if outcome.status == "awaiting_approval" and outcome.pending_tool_name:
            tool = self._tools.get(outcome.pending_tool_name)
            run.status = WorkflowStatus.AWAITING_APPROVAL.value
            approval = ApprovalRequest(
                id=uuid.uuid4(),
                organization_id=self._tenant.organization_id,
                workflow_run_id=run.id,
                requested_by_user_id=run.created_by_user_id or self._tenant.user_id,
                tool_name=tool.name,
                risk_level=tool.risk_level.value,
                tool_arguments=outcome.pending_tool_arguments,
                rationale=outcome.pending_rationale,
                status=ApprovalStatus.PENDING.value,
            )
            self._approval_repo.add(approval)
            await self._session.flush()
            self._audit.record(
                action="workflow.awaiting_approval",
                resource_type="workflow_run",
                resource_id=run.id,
                details={
                    "approval_id": str(approval.id),
                    "tool_name": tool.name,
                    "risk_level": tool.risk_level.value,
                    "step": run.current_step,
                },
            )
            if self._metrics is not None:
                self._metrics.record_workflow_outcome(
                    status=WorkflowStatus.AWAITING_APPROVAL.value,
                    llm_model=self._llm.model_name,
                    prompt_tokens=delta_prompt,
                    completion_tokens=delta_completion,
                    estimated_cost_usd=delta_cost,
                )
                self._metrics.record_approval_event(
                    decision="requested",
                    risk_level=tool.risk_level.value,
                )
            return approval

        if outcome.status == "failed":
            run.status = WorkflowStatus.FAILED.value
            run.error_message = outcome.error_message
            self._audit.record(
                action="workflow.failed",
                resource_type="workflow_run",
                resource_id=run.id,
                details={"step": run.current_step},
            )
            if self._metrics is not None:
                self._metrics.record_workflow_outcome(
                    status=WorkflowStatus.FAILED.value,
                    llm_model=self._llm.model_name,
                    prompt_tokens=delta_prompt,
                    completion_tokens=delta_completion,
                    estimated_cost_usd=delta_cost,
                )
            return None

        run.status = WorkflowStatus.COMPLETED.value
        run.final_answer = outcome.final_answer
        run.error_message = None
        self._audit.record(
            action="workflow.completed",
            resource_type="workflow_run",
            resource_id=run.id,
            details={
                "steps": run.current_step,
                "total_tokens": outcome.total_tokens,
                "estimated_cost_usd": outcome.estimated_cost_usd,
            },
        )
        if self._metrics is not None:
            self._metrics.record_workflow_outcome(
                status=WorkflowStatus.COMPLETED.value,
                llm_model=self._llm.model_name,
                prompt_tokens=delta_prompt,
                completion_tokens=delta_completion,
                estimated_cost_usd=delta_cost,
            )
        return None

    async def start_run(self, data: WorkflowRunCreateRequest) -> WorkflowRunResponse:
        """Create and execute a new tenant-scoped LangGraph workflow run."""
        run = WorkflowRun(
            id=uuid.uuid4(),
            organization_id=self._tenant.organization_id,
            created_by_user_id=self._tenant.user_id,
            status=WorkflowStatus.RUNNING.value,
            goal=data.goal,
            max_steps=data.max_steps,
            current_step=0,
            state_snapshot={"observations": []},
            usage_summary={},
        )
        self._run_repo.add(run)
        await self._session.flush()

        self._audit.record(
            action="workflow.started",
            resource_type="workflow_run",
            resource_id=run.id,
            details={"max_steps": data.max_steps},
        )

        agent = self._build_agent()
        outcome = await agent.run(goal=data.goal, max_steps=data.max_steps)
        pending_approval = await self._apply_outcome(run, outcome)

        await self._session.commit()
        await self._session.refresh(run)
        if pending_approval is not None:
            await self._session.refresh(pending_approval)

        return _to_workflow_response(run, pending_approval=pending_approval)

    async def list_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: WorkflowStatus | None = None,
    ) -> list[WorkflowRunResponse]:
        """List workflow runs belonging to the active organization."""
        runs = await self._run_repo.list_runs(
            limit=limit,
            offset=offset,
            status_filter=status_filter,
        )
        responses: list[WorkflowRunResponse] = []
        for run in runs:
            pending = (
                await self._approval_repo.get_pending_for_run(run.id)
                if run.status == WorkflowStatus.AWAITING_APPROVAL.value
                else None
            )
            responses.append(_to_workflow_response(run, pending_approval=pending))
        return responses

    async def get_run(self, run_id: uuid.UUID) -> WorkflowRunResponse:
        """Fetch one workflow run and its pending approval if paused."""
        run = await self._run_repo.get_by_id(run_id)
        if run is None:
            raise NotFoundError("Workflow run not found.")
        pending = (
            await self._approval_repo.get_pending_for_run(run.id)
            if run.status == WorkflowStatus.AWAITING_APPROVAL.value
            else None
        )
        return _to_workflow_response(run, pending_approval=pending)

    async def list_approvals(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: ApprovalStatus | None = None,
        workflow_run_id: uuid.UUID | None = None,
    ) -> list[ApprovalRequestResponse]:
        """List HITL approval requests scoped to the active organization."""
        approvals = await self._approval_repo.list_approvals(
            limit=limit,
            offset=offset,
            status_filter=status_filter,
            workflow_run_id=workflow_run_id,
        )
        return [_to_approval_response(item) for item in approvals]

    async def get_approval(self, approval_id: uuid.UUID) -> ApprovalRequestResponse:
        """Fetch one HITL approval request within the active organization."""
        approval = await self._approval_repo.get_by_id(approval_id)
        if approval is None:
            raise NotFoundError("Approval request not found.")
        return _to_approval_response(approval)

    async def approve_request(
        self,
        approval_id: uuid.UUID,
        data: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResponse:
        """Approve a pending tool call, execute it, and resume the LangGraph workflow."""
        approval = await self._approval_repo.get_by_id(approval_id)
        if approval is None:
            raise NotFoundError("Approval request not found.")
        if approval.status != ApprovalStatus.PENDING.value:
            raise ConflictError("Approval request has already been decided.")

        run = await self._run_repo.get_by_id(approval.workflow_run_id)
        if run is None:
            raise NotFoundError("Associated workflow run not found.")
        if run.status != WorkflowStatus.AWAITING_APPROVAL.value:
            raise ConflictError("Workflow run is not awaiting approval.")

        approved_ctx = self._build_tool_context(approved=True)
        tool_result = await self._tools.execute(
            approval.tool_name,
            dict(approval.tool_arguments),
            approved_ctx,
        )

        approval.status = ApprovalStatus.APPROVED.value
        approval.decided_by_user_id = self._tenant.user_id
        approval.decided_at = datetime.now(tz=UTC)
        approval.decision_comment = data.comment
        approval.execution_result = tool_result.output

        self._audit.record(
            action="approval.approved",
            resource_type="approval_request",
            resource_id=approval.id,
            details={
                "workflow_run_id": str(run.id),
                "tool_name": approval.tool_name,
                "risk_level": approval.risk_level,
            },
        )
        if self._metrics is not None:
            self._metrics.record_approval_event(
                decision="approved",
                risk_level=approval.risk_level,
            )

        observations = list(run.state_snapshot.get("observations", []))
        observations.append(
            {
                "step": run.current_step,
                "action": "approved_tool_executed",
                "tool_name": approval.tool_name,
                "status": "completed",
                "rationale": data.comment or "Approved by authorized human reviewer.",
                "output": tool_result.output,
            }
        )

        prior_usage = run.usage_summary
        prior_prompt = int(prior_usage.get("prompt_tokens", 0))
        prior_completion = int(prior_usage.get("completion_tokens", 0))
        prior_total = int(prior_usage.get("total_tokens", 0))
        prior_cost = float(prior_usage.get("estimated_cost_usd", 0.0))

        agent = self._build_agent()
        outcome = await agent.run(
            goal=run.goal,
            max_steps=run.max_steps,
            current_step=run.current_step,
            observations=observations,
            prompt_tokens=prior_prompt,
            completion_tokens=prior_completion,
            total_tokens=prior_total,
            estimated_cost_usd=prior_cost,
        )
        next_pending = await self._apply_outcome(
            run,
            outcome,
            prior_prompt_tokens=prior_prompt,
            prior_completion_tokens=prior_completion,
            prior_cost_usd=prior_cost,
        )

        await self._session.commit()
        await self._session.refresh(approval)
        await self._session.refresh(run)
        if next_pending is not None:
            await self._session.refresh(next_pending)

        return ApprovalDecisionResponse(
            approval=_to_approval_response(approval),
            workflow_run=_to_workflow_response(run, pending_approval=next_pending),
        )

    async def reject_request(
        self,
        approval_id: uuid.UUID,
        data: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResponse:
        """Reject a pending tool call, halt the workflow, and ensure zero side effects."""
        approval = await self._approval_repo.get_by_id(approval_id)
        if approval is None:
            raise NotFoundError("Approval request not found.")
        if approval.status != ApprovalStatus.PENDING.value:
            raise ConflictError("Approval request has already been decided.")

        run = await self._run_repo.get_by_id(approval.workflow_run_id)
        if run is None:
            raise NotFoundError("Associated workflow run not found.")
        if run.status != WorkflowStatus.AWAITING_APPROVAL.value:
            raise ConflictError("Workflow run is not awaiting approval.")

        approval.status = ApprovalStatus.REJECTED.value
        approval.decided_by_user_id = self._tenant.user_id
        approval.decided_at = datetime.now(tz=UTC)
        approval.decision_comment = data.comment
        approval.execution_result = None

        observations = list(run.state_snapshot.get("observations", []))
        observations.append(
            {
                "step": run.current_step,
                "action": "approval_rejected",
                "tool_name": approval.tool_name,
                "status": "rejected",
                "rationale": data.comment or "Rejected by human reviewer.",
            }
        )
        run.state_snapshot = {"observations": observations}
        run.status = WorkflowStatus.REJECTED.value
        reason_suffix = f" Reason: {data.comment}" if data.comment else ""
        run.final_answer = (
            f"Workflow halted because tool '{approval.tool_name}' was rejected.{reason_suffix}"
        )

        self._audit.record(
            action="approval.rejected",
            resource_type="approval_request",
            resource_id=approval.id,
            details={
                "workflow_run_id": str(run.id),
                "tool_name": approval.tool_name,
                "risk_level": approval.risk_level,
            },
        )
        if self._metrics is not None:
            self._metrics.record_approval_event(
                decision="rejected",
                risk_level=approval.risk_level,
            )
            self._metrics.record_workflow_outcome(
                status=WorkflowStatus.REJECTED.value,
                llm_model=self._llm.model_name,
            )

        await self._session.commit()
        await self._session.refresh(approval)
        await self._session.refresh(run)

        return ApprovalDecisionResponse(
            approval=_to_approval_response(approval),
            workflow_run=_to_workflow_response(run, pending_approval=None),
        )
