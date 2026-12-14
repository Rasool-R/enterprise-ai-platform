"""Central tool registry enforcing allowlists, validation, RBAC, timeouts, and HITL gates."""

import asyncio
import time
import uuid
from typing import Any

import structlog
from fastapi import status
from pydantic import ValidationError

from app.auth.roles import OrganizationRole, Permission
from app.core.exceptions import AppError, ForbiddenError, NotFoundError
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext
from app.tools.base import (
    BaseTool,
    ToolExecutionContext,
    ToolResult,
    compute_canonical_payload_hash,
)
from app.tools.models import ToolExecution, ToolExecutionStatus

logger = structlog.get_logger("app.tools.registry")


class ToolRegistry:
    """Stores registered tools and mediates every validated, permission-checked invocation."""

    def __init__(
        self,
        tools: list[BaseTool[Any]] | None = None,
        *,
        metrics: MetricsCollector | None = None,
        global_allowlist: set[str] | None = None,
    ) -> None:
        self._tools: dict[str, BaseTool[Any]] = {}
        self._metrics = metrics
        self._global_allowlist: set[str] | None = (
            set(global_allowlist) if global_allowlist is not None else None
        )
        self._org_allowlists: dict[uuid.UUID, set[str]] = {}
        self._role_allowlists: dict[OrganizationRole, set[str]] = {}
        if tools:
            for tool in tools:
                self.register(tool)

    def register(self, tool: BaseTool[Any]) -> None:
        """Register a tool under its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def set_org_allowlist(
        self,
        organization_id: uuid.UUID,
        allowed_tools: set[str] | None,
    ) -> None:
        """Configure or clear an explicit tool allowlist for one organization."""
        if allowed_tools is None:
            self._org_allowlists.pop(organization_id, None)
        else:
            self._org_allowlists[organization_id] = set(allowed_tools)

    def set_role_allowlist(
        self,
        role: OrganizationRole,
        allowed_tools: set[str] | None,
    ) -> None:
        """Configure or clear an explicit tool allowlist for one organization role."""
        if allowed_tools is None:
            self._role_allowlists.pop(role, None)
        else:
            self._role_allowlists[role] = set(allowed_tools)

    def is_tool_allowed(self, tool_name: str, tenant: TenantContext) -> bool:
        """Return True if global, organization, and role allowlists all permit the tool."""
        if self._global_allowlist is not None and tool_name not in self._global_allowlist:
            return False
        org_allowed = self._org_allowlists.get(tenant.organization_id)
        if org_allowed is not None and tool_name not in org_allowed:
            return False
        role_allowed = self._role_allowlists.get(tenant.role)
        return not (role_allowed is not None and tool_name not in role_allowed)

    def get(self, name: str) -> BaseTool[Any]:
        """Return a registered tool or raise NotFoundError."""
        tool = self._tools.get(name)
        if tool is None:
            raise NotFoundError(f"Tool '{name}' is not registered.")
        return tool

    def list_tools(self, *, tenant: TenantContext | None = None) -> list[BaseTool[Any]]:
        """List registered tools filtered by allowlists and caller permissions."""
        ordered = sorted(self._tools.values(), key=lambda t: t.name)
        if tenant is None:
            return ordered

        visible: list[BaseTool[Any]] = []
        for tool in ordered:
            if not self.is_tool_allowed(tool.name, tenant):
                continue
            if tenant.has_permission(tool.required_permission) or (
                tool.requires_approval and tenant.has_permission(Permission.WORKFLOWS_RUN)
            ):
                visible.append(tool)
        return visible

    def list_mcp_schemas(self, *, tenant: TenantContext | None = None) -> list[dict[str, Any]]:
        """Return MCP-compatible tool descriptors for discovery endpoints."""
        return [tool.to_mcp_schema() for tool in self.list_tools(tenant=tenant)]

    def list_openai_tools(self, *, tenant: TenantContext | None = None) -> list[dict[str, Any]]:
        """Return OpenAI function-calling schemas for LLM planning."""
        return [tool.to_openai_tool() for tool in self.list_tools(tenant=tenant)]

    @staticmethod
    def _record_execution(
        *,
        ctx: ToolExecutionContext,
        tool: BaseTool[Any],
        exec_status: ToolExecutionStatus,
        payload_hash: str,
        duration_ms: float,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if not ctx.record_execution:
            return
        ctx.session.add(
            ToolExecution(
                id=uuid.uuid4(),
                organization_id=ctx.tenant.organization_id,
                workflow_run_id=ctx.workflow_run_id,
                approval_request_id=ctx.approval_request_id,
                actor_user_id=ctx.tenant.user_id,
                tool_name=tool.name,
                risk_level=tool.risk_level.value,
                status=exec_status.value,
                approved=ctx.approved,
                payload_hash=payload_hash,
                duration_ms=round(duration_ms, 2),
                error_code=error_code,
                error_message=error_message[:1000] if error_message else None,
            )
        )

    async def execute(
        self,
        name: str,
        raw_arguments: dict[str, Any],
        ctx: ToolExecutionContext,
    ) -> ToolResult:
        """Validate arguments, enforce allowlists, RBAC, timeouts, and HITL gates."""
        started = time.perf_counter()
        tool = self.get(name)
        arg_hash = compute_canonical_payload_hash({"tool_name": name, "arguments": raw_arguments})

        if not self.is_tool_allowed(name, ctx.tenant):
            duration_ms = (time.perf_counter() - started) * 1000.0
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="policy_blocked")
            self._record_execution(
                ctx=ctx,
                tool=tool,
                exec_status=ToolExecutionStatus.BLOCKED,
                payload_hash=arg_hash,
                duration_ms=duration_ms,
                error_code="tool_not_allowed",
                error_message=f"Tool '{name}' is blocked by allowlist policy.",
            )
            raise ForbiddenError(f"Tool '{name}' is not permitted by organization or role allowlist.")

        try:
            validated = tool.input_model.model_validate(raw_arguments)
        except ValidationError as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="invalid_arguments")
            self._record_execution(
                ctx=ctx,
                tool=tool,
                exec_status=ToolExecutionStatus.FAILED,
                payload_hash=arg_hash,
                duration_ms=duration_ms,
                error_code="invalid_tool_arguments",
                error_message=f"Invalid arguments for tool '{name}'.",
            )
            raise AppError(
                f"Invalid arguments for tool '{name}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="invalid_tool_arguments",
                details={
                    "tool_name": name,
                    "errors": exc.errors(include_url=False, include_context=False),
                },
            ) from exc

        validated_payload = validated.model_dump(mode="json")
        validated_hash = compute_canonical_payload_hash({"tool_name": name, "arguments": validated_payload})

        if tool.requires_approval and not ctx.approved:
            can_propose = ctx.tenant.has_permission(tool.required_permission) or ctx.tenant.has_permission(
                Permission.WORKFLOWS_RUN
            )
            duration_ms = (time.perf_counter() - started) * 1000.0
            if not can_propose:
                if self._metrics is not None:
                    self._metrics.record_tool_execution(tool_name=name, outcome="forbidden")
                self._record_execution(
                    ctx=ctx,
                    tool=tool,
                    exec_status=ToolExecutionStatus.BLOCKED,
                    payload_hash=validated_hash,
                    duration_ms=duration_ms,
                    error_code="forbidden",
                    error_message=f"Missing permission to propose tool '{name}'.",
                )
                raise ForbiddenError(f"Missing permission to propose approval-gated tool '{name}'.")
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="requires_approval")
            self._record_execution(
                ctx=ctx,
                tool=tool,
                exec_status=ToolExecutionStatus.REQUIRES_APPROVAL,
                payload_hash=validated_hash,
                duration_ms=duration_ms,
            )
            logger.info(
                "tool_execution_requires_approval",
                tool_name=name,
                risk_level=tool.risk_level.value,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                requires_approval=True,
                output={"validated_arguments": validated_payload},
                error="Human approval is required before executing this tool.",
                duration_ms=round(duration_ms, 2),
            )

        if not ctx.tenant.has_permission(tool.required_permission):
            duration_ms = (time.perf_counter() - started) * 1000.0
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="forbidden")
            self._record_execution(
                ctx=ctx,
                tool=tool,
                exec_status=ToolExecutionStatus.BLOCKED,
                payload_hash=validated_hash,
                duration_ms=duration_ms,
                error_code="forbidden",
                error_message=f"Missing required permission for tool '{name}'.",
            )
            raise ForbiddenError(
                f"Missing required permission '{tool.required_permission.value}' " f"for tool '{name}'."
            )

        timeout_s = (
            tool.timeout_seconds
            if tool.timeout_seconds is not None
            else ctx.settings.tool_default_timeout_seconds
        )
        try:
            output = await asyncio.wait_for(tool.run(validated, ctx), timeout=timeout_s)
        except TimeoutError as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="timeout")
            self._record_execution(
                ctx=ctx,
                tool=tool,
                exec_status=ToolExecutionStatus.TIMEOUT,
                payload_hash=validated_hash,
                duration_ms=duration_ms,
                error_code="tool_timeout",
                error_message=f"Tool '{name}' exceeded timeout of {timeout_s:.1f}s.",
            )
            logger.warning("tool_execution_timed_out", tool_name=name, timeout_seconds=timeout_s)
            raise AppError(
                f"Tool '{name}' exceeded its execution timeout of {timeout_s:.1f}s.",
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                error_code="tool_timeout",
            ) from exc

        duration_ms = (time.perf_counter() - started) * 1000.0
        if self._metrics is not None:
            self._metrics.record_tool_execution(tool_name=name, outcome="succeeded")
        self._record_execution(
            ctx=ctx,
            tool=tool,
            exec_status=ToolExecutionStatus.SUCCEEDED,
            payload_hash=validated_hash,
            duration_ms=duration_ms,
        )
        logger.info(
            "tool_execution_succeeded",
            tool_name=name,
            risk_level=tool.risk_level.value,
            approved=ctx.approved,
            duration_ms=round(duration_ms, 2),
        )
        return ToolResult(
            tool_name=name,
            success=True,
            output=output,
            requires_approval=False,
            duration_ms=round(duration_ms, 2),
        )
