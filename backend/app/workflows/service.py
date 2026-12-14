"""Workflow persistence, hardened HITL approval verification, cancellation, and resume service."""

import hmac
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.roles import Permission
from app.core.config import Settings
from app.core.exceptions import ConflictError, ForbiddenError, NotFoundError
from app.core.metrics import MetricsCollector
from app.core.tracing import LLMTracer, TraceEvent
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.tenants.audit import AuditService
from app.tools.base import (
    ToolExecutionContext,
    ToolRiskLevel,
    compute_approval_payload_hash,
)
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

_TERMINAL_WORKFLOW_STATUSES: frozenset[str] = frozenset(
    {
        WorkflowStatus.COMPLETED.value,
        WorkflowStatus.REJECTED.value,
        WorkflowStatus.CANCELLED.value,
        WorkflowStatus.FAILED.value,
    }
)


def _is_approval_expired(approval: ApprovalRequest, *, now: datetime | None = None) -> bool:
    if approval.status == ApprovalStatus.EXPIRED.value:
        return True
    if approval.status != ApprovalStatus.PENDING.value or approval.expires_at is None:
        return False
    current = now or datetime.now(tz=UTC)
    return approval.expires_at <= current


def _to_approval_response(approval: ApprovalRequest) -> ApprovalRequestResponse:
    return ApprovalRequestResponse(
        id=approval.id,
        organization_id=approval.organization_id,
        workflow_run_id=approval.workflow_run_id,
        requested_by_user_id=approval.requested_by_user_id,
        decided_by_user_id=approval.decided_by_user_id,
        cancelled_by_user_id=approval.cancelled_by_user_id,
        tool_name=approval.tool_name,
        risk_level=ToolRiskLevel(approval.risk_level),
        tool_arguments=dict(approval.tool_arguments),
        payload_hash=approval.payload_hash,
        rationale=approval.rationale,
        status=ApprovalStatus(approval.status),
        expires_at=approval.expires_at,
        is_expired=_is_approval_expired(approval),
        decision_comment=approval.decision_comment,
        decided_at=approval.decided_at,
        cancelled_at=approval.cancelled_at,
        execution_result=(dict(approval.execution_result) if approval.execution_result is not None else None),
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
        idempotency_key=run.idempotency_key,
        status=WorkflowStatus(run.status),
        goal=run.goal,
        max_steps=run.max_steps,
        current_step=run.current_step,
        final_answer=run.final_answer,
        error_message=run.error_message,
        steps=_parse_step_traces(run.state_snapshot),
        usage_summary=dict(run.usage_summary),
        pending_approval=(_to_approval_response(pending_approval) if pending_approval is not None else None),
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


class WorkflowService:
    """Orchestrates tenant-scoped LangGraph runs, persistence, and hardened HITL approvals."""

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
        tracer: LLMTracer | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._settings = settings
        self._embeddings = embedding_provider
        self._llm = llm_provider
        self._storage = storage
        self._tools = tool_registry
        self._metrics = metrics
        self._tracer = tracer
        self._run_repo = WorkflowRunRepository(session=session, tenant=tenant)
        self._approval_repo = ApprovalRequestRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    async def _emit_trace(
        self,
        *,
        name: str,
        run: WorkflowRun,
        latency_ms: float,
        extra_output: dict[str, Any] | None = None,
    ) -> None:
        if self._tracer is None:
            return
        req_id = structlog.contextvars.get_contextvars().get("request_id")
        usage = run.usage_summary
        await self._tracer.emit(
            TraceEvent.from_duration(
                name=name,
                latency_ms=latency_ms,
                trace_id=str(req_id) if req_id else str(run.id),
                organization_id=str(self._tenant.organization_id),
                user_id=str(self._tenant.user_id),
                input_data={
                    "workflow_run_id": str(run.id),
                    "max_steps": run.max_steps,
                    "goal_chars": len(run.goal),
                },
                output_data={
                    "status": run.status,
                    "current_step": run.current_step,
                    **(extra_output or {}),
                },
                metadata={"workflow_run_id": str(run.id)},
                model=self._llm.model_name,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                total_tokens=int(usage.get("total_tokens", 0)),
                estimated_cost_usd=float(usage.get("estimated_cost_usd", 0.0)),
                status=run.status,
                error=run.error_message,
            )
        )

    def _build_tool_context(
        self,
        *,
        approved: bool,
        workflow_run_id: uuid.UUID | None = None,
        approval_request_id: uuid.UUID | None = None,
    ) -> ToolExecutionContext:
        return ToolExecutionContext(
            tenant=self._tenant,
            session=self._session,
            settings=self._settings,
            embedding_provider=self._embeddings,
            llm_provider=self._llm,
            storage=self._storage,
            approved=approved,
            workflow_run_id=workflow_run_id,
            approval_request_id=approval_request_id,
            record_execution=True,
        )

    def _build_agent(self, *, workflow_run_id: uuid.UUID) -> WorkflowAgent:
        return WorkflowAgent(
            llm_provider=self._llm,
            tool_registry=self._tools,
            tool_context=self._build_tool_context(
                approved=False,
                workflow_run_id=workflow_run_id,
            ),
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
            payload_hash = compute_approval_payload_hash(
                organization_id=self._tenant.organization_id,
                workflow_run_id=run.id,
                tool_name=tool.name,
                tool_arguments=outcome.pending_tool_arguments,
            )
            expires_at = datetime.now(tz=UTC) + timedelta(minutes=self._settings.approval_default_ttl_minutes)
            approval = ApprovalRequest(
                id=uuid.uuid4(),
                organization_id=self._tenant.organization_id,
                workflow_run_id=run.id,
                requested_by_user_id=run.created_by_user_id or self._tenant.user_id,
                tool_name=tool.name,
                risk_level=tool.risk_level.value,
                tool_arguments=outcome.pending_tool_arguments,
                payload_hash=payload_hash,
                rationale=outcome.pending_rationale,
                status=ApprovalStatus.PENDING.value,
                expires_at=expires_at,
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
                    "payload_hash": payload_hash,
                    "expires_at": expires_at.isoformat(),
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
        """Create and execute a tenant-scoped workflow run with optional idempotency."""
        started = time.perf_counter()
        if data.idempotency_key is not None:
            existing = await self._run_repo.get_by_idempotency_key(data.idempotency_key)
            if existing is not None:
                pending = (
                    await self._approval_repo.get_pending_for_run(existing.id)
                    if existing.status == WorkflowStatus.AWAITING_APPROVAL.value
                    else None
                )
                return _to_workflow_response(existing, pending_approval=pending)

        run_id = uuid.uuid4()
        run = WorkflowRun(
            id=run_id,
            organization_id=self._tenant.organization_id,
            created_by_user_id=self._tenant.user_id,
            idempotency_key=data.idempotency_key,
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
            details={
                "max_steps": data.max_steps,
                "has_idempotency_key": data.idempotency_key is not None,
            },
        )

        agent = self._build_agent(workflow_run_id=run.id)
        outcome = await agent.run(goal=data.goal, max_steps=data.max_steps)
        pending_approval = await self._apply_outcome(run, outcome)

        await self._session.commit()
        await self._session.refresh(run)
        if pending_approval is not None:
            await self._session.refresh(pending_approval)

        await self._emit_trace(
            name="workflow.run",
            run=run,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            extra_output={
                "pending_approval_id": str(pending_approval.id) if pending_approval else None,
            },
        )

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

    async def cancel_run(
        self,
        run_id: uuid.UUID,
        data: ApprovalDecisionRequest,
    ) -> WorkflowRunResponse:
        """Cancel an active or paused workflow run and invalidate any pending approval."""
        run = await self._run_repo.get_by_id(run_id)
        if run is None:
            raise NotFoundError("Workflow run not found.")

        is_creator = run.created_by_user_id == self._tenant.user_id
        can_manage = self._tenant.has_permission(Permission.APPROVALS_DECIDE)
        if not (is_creator or can_manage):
            raise ForbiddenError("Only the workflow creator or an approver may cancel this run.")

        if run.status in _TERMINAL_WORKFLOW_STATUSES:
            raise ConflictError(f"Workflow run is already in terminal status '{run.status}'.")

        now = datetime.now(tz=UTC)
        pending = await self._approval_repo.get_pending_for_run(run.id)
        if pending is not None:
            pending.status = ApprovalStatus.CANCELLED.value
            pending.cancelled_by_user_id = self._tenant.user_id
            pending.cancelled_at = now
            pending.decision_comment = data.comment or "Cancelled with parent workflow run."
            pending.execution_result = None
            self._audit.record(
                action="approval.cancelled",
                resource_type="approval_request",
                resource_id=pending.id,
                details={
                    "workflow_run_id": str(run.id),
                    "tool_name": pending.tool_name,
                    "risk_level": pending.risk_level,
                },
            )
            if self._metrics is not None:
                self._metrics.record_approval_event(
                    decision="cancelled",
                    risk_level=pending.risk_level,
                )

        observations = list(run.state_snapshot.get("observations", []))
        observations.append(
            {
                "step": run.current_step,
                "action": "workflow_cancelled",
                "tool_name": pending.tool_name if pending is not None else None,
                "status": "cancelled",
                "rationale": data.comment or "Workflow cancelled by authorized user.",
            }
        )
        run.state_snapshot = {"observations": observations}
        run.status = WorkflowStatus.CANCELLED.value
        reason_suffix = f" Reason: {data.comment}" if data.comment else ""
        run.final_answer = f"Workflow cancelled prior to completion.{reason_suffix}"

        self._audit.record(
            action="workflow.cancelled",
            resource_type="workflow_run",
            resource_id=run.id,
            details={"step": run.current_step},
        )
        if self._metrics is not None:
            self._metrics.record_workflow_outcome(
                status=WorkflowStatus.CANCELLED.value,
                llm_model=self._llm.model_name,
            )

        await self._session.commit()
        await self._session.refresh(run)
        return _to_workflow_response(run, pending_approval=None)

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
        """Re-verify state, expiry, and payload hash, then execute tool and resume LangGraph."""
        started = time.perf_counter()
        approval = await self._approval_repo.get_by_id(approval_id)
        if approval is None:
            raise NotFoundError("Approval request not found.")
        if approval.status != ApprovalStatus.PENDING.value:
            raise ConflictError(f"Approval request cannot be approved from status '{approval.status}'.")

        run = await self._run_repo.get_by_id(approval.workflow_run_id)
        if run is None:
            raise NotFoundError("Associated workflow run not found.")

        now = datetime.now(tz=UTC)
        if _is_approval_expired(approval, now=now):
            approval.status = ApprovalStatus.EXPIRED.value
            approval.decision_comment = "Approval request expired before authorization."
            approval.execution_result = None
            if run.status == WorkflowStatus.AWAITING_APPROVAL.value:
                run.status = WorkflowStatus.FAILED.value
                run.error_message = "Pending approval request expired before decision."
            self._audit.record(
                action="approval.expired",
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
                    decision="expired",
                    risk_level=approval.risk_level,
                )
            await self._session.commit()
            raise ConflictError("Approval request has expired and cannot be executed.")

        if run.status != WorkflowStatus.AWAITING_APPROVAL.value:
            raise ConflictError("Workflow run is not awaiting approval.")

        # Re-verify cryptographic payload integrity before executing any side effect.
        recomputed_hash = compute_approval_payload_hash(
            organization_id=approval.organization_id,
            workflow_run_id=approval.workflow_run_id,
            tool_name=approval.tool_name,
            tool_arguments=dict(approval.tool_arguments),
        )
        if not approval.payload_hash or not hmac.compare_digest(
            recomputed_hash,
            approval.payload_hash,
        ):
            approval.status = ApprovalStatus.CANCELLED.value
            approval.cancelled_by_user_id = self._tenant.user_id
            approval.cancelled_at = now
            approval.decision_comment = "Approval invalidated due to payload integrity mismatch."
            approval.execution_result = None
            run.status = WorkflowStatus.FAILED.value
            run.error_message = "Approval invalidated due to payload hash mismatch."
            self._audit.record(
                action="approval.integrity_violation",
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
                    decision="integrity_violation",
                    risk_level=approval.risk_level,
                )
            await self._session.commit()
            raise ConflictError(
                "Approval payload integrity verification failed; request has been invalidated."
            )

        if data.expected_payload_hash is not None and not hmac.compare_digest(
            data.expected_payload_hash,
            recomputed_hash,
        ):
            raise ConflictError("Provided expected_payload_hash does not match the pending approval payload.")

        approved_ctx = self._build_tool_context(
            approved=True,
            workflow_run_id=run.id,
            approval_request_id=approval.id,
        )
        tool_result = await self._tools.execute(
            approval.tool_name,
            dict(approval.tool_arguments),
            approved_ctx,
        )

        approval.status = ApprovalStatus.APPROVED.value
        approval.decided_by_user_id = self._tenant.user_id
        approval.decided_at = now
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
                "payload_hash": recomputed_hash,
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

        agent = self._build_agent(workflow_run_id=run.id)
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

        await self._emit_trace(
            name="approval.approved_resume",
            run=run,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            extra_output={
                "approval_id": str(approval.id),
                "tool_name": approval.tool_name,
            },
        )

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
            raise ConflictError(f"Approval request cannot be rejected from status '{approval.status}'.")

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
        run.final_answer = f"Workflow halted because tool '{approval.tool_name}' was rejected.{reason_suffix}"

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

    async def cancel_request(
        self,
        approval_id: uuid.UUID,
        data: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResponse:
        """Cancel a pending approval request (allowed for requester or approver) and halt run."""
        approval = await self._approval_repo.get_by_id(approval_id)
        if approval is None:
            raise NotFoundError("Approval request not found.")

        is_requester = approval.requested_by_user_id == self._tenant.user_id
        can_decide = self._tenant.has_permission(Permission.APPROVALS_DECIDE)
        if not (is_requester or can_decide):
            raise ForbiddenError(
                "Only the requester or an authorized approver may cancel this approval request."
            )

        if approval.status != ApprovalStatus.PENDING.value:
            raise ConflictError(f"Approval request cannot be cancelled from status '{approval.status}'.")

        run = await self._run_repo.get_by_id(approval.workflow_run_id)
        if run is None:
            raise NotFoundError("Associated workflow run not found.")

        now = datetime.now(tz=UTC)
        approval.status = ApprovalStatus.CANCELLED.value
        approval.cancelled_by_user_id = self._tenant.user_id
        approval.cancelled_at = now
        approval.decision_comment = data.comment
        approval.execution_result = None

        observations = list(run.state_snapshot.get("observations", []))
        observations.append(
            {
                "step": run.current_step,
                "action": "approval_cancelled",
                "tool_name": approval.tool_name,
                "status": "cancelled",
                "rationale": data.comment or "Cancelled prior to authorization.",
            }
        )
        run.state_snapshot = {"observations": observations}
        run.status = WorkflowStatus.CANCELLED.value
        reason_suffix = f" Reason: {data.comment}" if data.comment else ""
        run.final_answer = f"Workflow cancelled before executing tool '{approval.tool_name}'.{reason_suffix}"

        self._audit.record(
            action="approval.cancelled",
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
                decision="cancelled",
                risk_level=approval.risk_level,
            )
            self._metrics.record_workflow_outcome(
                status=WorkflowStatus.CANCELLED.value,
                llm_model=self._llm.model_name,
            )

        await self._session.commit()
        await self._session.refresh(approval)
        await self._session.refresh(run)

        return ApprovalDecisionResponse(
            approval=_to_approval_response(approval),
            workflow_run=_to_workflow_response(run, pending_approval=None),
        )
