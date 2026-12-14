"""Pydantic request and response schemas for agent workflows and hardened HITL approvals."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.tools.base import ToolRiskLevel
from app.workflows.models import ApprovalStatus, WorkflowStatus


class WorkflowRunCreateRequest(BaseModel):
    """Input payload to start a new LangGraph agent workflow run."""

    goal: str = Field(min_length=2, max_length=4000)
    max_steps: int = Field(default=5, ge=1, le=10)
    idempotency_key: str | None = Field(default=None, max_length=128)

    @field_validator("goal")
    @classmethod
    def strip_goal(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Goal must contain at least 2 non-whitespace characters.")
        return cleaned

    @field_validator("idempotency_key")
    @classmethod
    def clean_idempotency_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ApprovalDecisionRequest(BaseModel):
    """Reviewer comment and optional payload hash assertion for approve/reject/cancel."""

    comment: str | None = Field(default=None, max_length=1000)
    expected_payload_hash: str | None = Field(default=None, min_length=64, max_length=64)

    @field_validator("comment")
    @classmethod
    def strip_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("expected_payload_hash")
    @classmethod
    def normalize_hash(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip().lower()


class WorkflowStepTrace(BaseModel):
    """Single audited step recorded during agent execution."""

    step: int
    action: str
    tool_name: str | None = None
    status: str
    rationale: str | None = None
    output: dict[str, Any] | None = None
    error: str | None = None


class ApprovalRequestResponse(BaseModel):
    """Serialized HITL approval request with cryptographic hash, expiry, and decision info."""

    id: uuid.UUID
    organization_id: uuid.UUID
    workflow_run_id: uuid.UUID
    requested_by_user_id: uuid.UUID | None
    decided_by_user_id: uuid.UUID | None
    cancelled_by_user_id: uuid.UUID | None = None
    tool_name: str
    risk_level: ToolRiskLevel
    tool_arguments: dict[str, Any]
    payload_hash: str
    rationale: str | None
    status: ApprovalStatus
    expires_at: datetime | None = None
    is_expired: bool = False
    decision_comment: str | None
    decided_at: datetime | None
    cancelled_at: datetime | None = None
    execution_result: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class WorkflowRunResponse(BaseModel):
    """Serialized state, trace, usage, idempotency key, and pending approval of a run."""

    id: uuid.UUID
    organization_id: uuid.UUID
    created_by_user_id: uuid.UUID | None
    idempotency_key: str | None = None
    status: WorkflowStatus
    goal: str
    max_steps: int
    current_step: int
    final_answer: str | None
    error_message: str | None
    steps: list[WorkflowStepTrace]
    usage_summary: dict[str, Any]
    pending_approval: ApprovalRequestResponse | None = None
    created_at: datetime
    updated_at: datetime


class ApprovalDecisionResponse(BaseModel):
    """Combined response returning the decided approval and resumed/updated workflow run."""

    approval: ApprovalRequestResponse
    workflow_run: WorkflowRunResponse
