"""Pydantic schemas for tool discovery, execution, and execution audit logs."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.tools.base import ToolRiskLevel
from app.tools.models import ToolExecutionStatus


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
    duration_ms: float = 0.0


class ToolExecutionResponse(BaseModel):
    """Serialized content-free audit record for a recorded tool invocation."""

    id: uuid.UUID
    organization_id: uuid.UUID
    workflow_run_id: uuid.UUID | None
    approval_request_id: uuid.UUID | None
    actor_user_id: uuid.UUID | None
    tool_name: str
    risk_level: ToolRiskLevel
    status: ToolExecutionStatus
    approved: bool
    payload_hash: str
    duration_ms: float
    error_code: str | None
    error_message: str | None
    created_at: datetime
