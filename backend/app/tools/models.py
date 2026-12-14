"""ORM model recording tenant-scoped enterprise tool execution attempts."""

import uuid
from enum import StrEnum

from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, Index, String, Text, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.tenant import TenantEntity
from app.tools.base import ToolRiskLevel


class ToolExecutionStatus(StrEnum):
    """Outcome classification of a recorded tool invocation."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"
    BLOCKED = "blocked"
    REQUIRES_APPROVAL = "requires_approval"


_VALID_RISK_LEVELS_SQL = ", ".join(f"'{r.value}'" for r in ToolRiskLevel)
_VALID_EXEC_STATUSES_SQL = ", ".join(f"'{s.value}'" for s in ToolExecutionStatus)


class ToolExecution(TenantEntity):
    """Content-free audit ledger of every tool invocation attempt within a tenant."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        CheckConstraint(f"risk_level IN ({_VALID_RISK_LEVELS_SQL})", name="valid_risk_level"),
        CheckConstraint(f"status IN ({_VALID_EXEC_STATUSES_SQL})", name="valid_status"),
        Index("ix_tool_executions_org_tool", "organization_id", "tool_name"),
        Index("ix_tool_executions_org_status", "organization_id", "status"),
    )

    workflow_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("workflow_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    approval_request_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("approval_requests.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    approved: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
        server_default=text("0"),
    )
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
