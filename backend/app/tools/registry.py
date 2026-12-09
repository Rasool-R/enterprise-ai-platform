"""Central tool registry enforcing argument validation, RBAC, and HITL approval gates."""

from typing import Any

import structlog
from fastapi import status
from pydantic import ValidationError

from app.auth.roles import Permission
from app.core.exceptions import AppError, ForbiddenError, NotFoundError
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext
from app.tools.base import BaseTool, ToolExecutionContext, ToolResult

logger = structlog.get_logger("app.tools.registry")


class ToolRegistry:
    """Stores registered tools and mediates every validated, permission-checked invocation."""

    def __init__(
        self,
        tools: list[BaseTool[Any]] | None = None,
        *,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._tools: dict[str, BaseTool[Any]] = {}
        self._metrics = metrics
        if tools:
            for tool in tools:
                self.register(tool)

    def register(self, tool: BaseTool[Any]) -> None:
        """Register a tool under its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool[Any]:
        """Return a registered tool or raise NotFoundError."""
        tool = self._tools.get(name)
        if tool is None:
            raise NotFoundError(f"Tool '{name}' is not registered.")
        return tool

    def list_tools(self, *, tenant: TenantContext | None = None) -> list[BaseTool[Any]]:
        """List registered tools, optionally filtered to those usable or proposable by tenant."""
        ordered = sorted(self._tools.values(), key=lambda t: t.name)
        if tenant is None:
            return ordered

        visible: list[BaseTool[Any]] = []
        for tool in ordered:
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

    async def execute(
        self,
        name: str,
        raw_arguments: dict[str, Any],
        ctx: ToolExecutionContext,
    ) -> ToolResult:
        """Validate arguments, enforce RBAC and approval gates, and execute the tool."""
        tool = self.get(name)

        try:
            validated = tool.input_model.model_validate(raw_arguments)
        except ValidationError as exc:
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="invalid_arguments")
            raise AppError(
                f"Invalid arguments for tool '{name}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="invalid_tool_arguments",
                details={
                    "tool_name": name,
                    "errors": exc.errors(include_url=False, include_context=False),
                },
            ) from exc

        if tool.requires_approval and not ctx.approved:
            can_propose = ctx.tenant.has_permission(
                tool.required_permission
            ) or ctx.tenant.has_permission(Permission.WORKFLOWS_RUN)
            if not can_propose:
                if self._metrics is not None:
                    self._metrics.record_tool_execution(tool_name=name, outcome="forbidden")
                raise ForbiddenError(f"Missing permission to propose approval-gated tool '{name}'.")
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="requires_approval")
            logger.info(
                "tool_execution_requires_approval",
                tool_name=name,
                risk_level=tool.risk_level.value,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                requires_approval=True,
                output={"validated_arguments": validated.model_dump(mode="json")},
                error="Human approval is required before executing this tool.",
            )

        if not ctx.tenant.has_permission(tool.required_permission):
            if self._metrics is not None:
                self._metrics.record_tool_execution(tool_name=name, outcome="forbidden")
            raise ForbiddenError(
                f"Missing required permission '{tool.required_permission.value}' "
                f"for tool '{name}'."
            )

        output = await tool.run(validated, ctx)
        if self._metrics is not None:
            self._metrics.record_tool_execution(tool_name=name, outcome="succeeded")
        logger.info(
            "tool_execution_succeeded",
            tool_name=name,
            risk_level=tool.risk_level.value,
            approved=ctx.approved,
        )
        return ToolResult(
            tool_name=name,
            success=True,
            output=output,
            requires_approval=False,
        )
