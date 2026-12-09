"""Pydantic schemas for tool discovery and execution endpoints."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolAnnotationsResponse(BaseModel):
    """MCP-compatible risk and permission metadata for one tool."""

    readOnlyHint: bool
    destructiveHint: bool
    requiresApproval: bool
    riskLevel: str
    requiredPermission: str


class ToolDescriptorResponse(BaseModel):
    """MCP-compatible tool definition returned by discovery endpoints."""

    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str
    inputSchema: dict[str, Any]
    annotations: ToolAnnotationsResponse


class ToolExecuteRequest(BaseModel):
    """Arguments payload for invoking a registered tool."""

    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolExecuteResponse(BaseModel):
    """Result payload returned after a direct tool invocation attempt."""

    tool_name: str
    success: bool
    requires_approval: bool
    output: dict[str, Any]
    error: str | None = None
