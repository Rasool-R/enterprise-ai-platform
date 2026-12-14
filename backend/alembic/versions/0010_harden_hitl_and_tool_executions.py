"""Harden HITL approvals with payload hashing, expiry, cancellation, and add tool_executions.

Revision ID: 0010_hitl_hardening_rls
Revises: 0009_conversations_rls
Create Date: 2026-12-11 22:30:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from app.db.rls import disable_tenant_rls_statements, enable_tenant_rls_statements
from sqlalchemy.dialects import postgresql

revision: str = "0010_hitl_hardening_rls"
down_revision: str | None = "0009_conversations_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add idempotency, payload hash, expiry, cancellation, and RLS-enforced tool_executions."""
    # 1. Extend workflow_runs with idempotency_key and 'cancelled' status.
    op.add_column(
        "workflow_runs",
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
    )
    op.create_index(
        "uq_workflow_runs_org_idempotency_key",
        "workflow_runs",
        ["organization_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.drop_constraint("ck_workflow_runs_valid_status", "workflow_runs", type_="check")
    op.create_check_constraint(
        "ck_workflow_runs_valid_status",
        "workflow_runs",
        "status IN ('pending', 'running', 'awaiting_approval', "
        "'completed', 'rejected', 'cancelled', 'failed')",
    )

    # 2. Extend approval_requests with payload_hash, expires_at, cancellation, and new statuses.
    op.add_column(
        "approval_requests",
        sa.Column(
            "payload_hash",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("''"),
        ),
    )
    op.add_column(
        "approval_requests",
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "approval_requests",
        sa.Column("cancelled_by_user_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column(
        "approval_requests",
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_approval_requests_cancelled_by_user_id_users",
        "approval_requests",
        "users",
        ["cancelled_by_user_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_approval_requests_cancelled_by_user_id",
        "approval_requests",
        ["cancelled_by_user_id"],
    )
    op.create_index(
        "ix_approval_requests_expires_at",
        "approval_requests",
        ["organization_id", "status", "expires_at"],
    )
    op.drop_constraint("ck_approval_requests_valid_status", "approval_requests", type_="check")
    op.create_check_constraint(
        "ck_approval_requests_valid_status",
        "approval_requests",
        "status IN ('pending', 'approved', 'rejected', 'cancelled', 'expired')",
    )

    # 3. Create tenant-scoped tool_executions table with forced PostgreSQL RLS.
    op.create_table(
        "tool_executions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("workflow_run_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("approval_request_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("actor_user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("risk_level", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "approved",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "duration_ms",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_tool_executions"),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_tool_executions_organization_id_organizations",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workflow_run_id"],
            ["workflow_runs.id"],
            name="fk_tool_executions_workflow_run_id_workflow_runs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["approval_request_id"],
            ["approval_requests.id"],
            name="fk_tool_executions_approval_request_id_approval_requests",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["actor_user_id"],
            ["users.id"],
            name="fk_tool_executions_actor_user_id_users",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "risk_level IN ('read_only', 'mutating', 'high_impact')",
            name="ck_tool_executions_valid_risk_level",
        ),
        sa.CheckConstraint(
            "status IN ('succeeded', 'failed', 'timeout', 'blocked', 'requires_approval')",
            name="ck_tool_executions_valid_status",
        ),
    )

    op.create_index("ix_tool_executions_organization_id", "tool_executions", ["organization_id"])
    op.create_index("ix_tool_executions_workflow_run_id", "tool_executions", ["workflow_run_id"])
    op.create_index(
        "ix_tool_executions_approval_request_id",
        "tool_executions",
        ["approval_request_id"],
    )
    op.create_index("ix_tool_executions_actor_user_id", "tool_executions", ["actor_user_id"])
    op.create_index(
        "ix_tool_executions_org_tool",
        "tool_executions",
        ["organization_id", "tool_name"],
    )
    op.create_index(
        "ix_tool_executions_org_status",
        "tool_executions",
        ["organization_id", "status"],
    )

    for statement in enable_tenant_rls_statements("tool_executions"):
        op.execute(statement)


def downgrade() -> None:
    """Drop tool_executions and revert workflow_runs / approval_requests hardening columns."""
    for statement in disable_tenant_rls_statements("tool_executions"):
        op.execute(statement)

    op.drop_index("ix_tool_executions_org_status", table_name="tool_executions")
    op.drop_index("ix_tool_executions_org_tool", table_name="tool_executions")
    op.drop_index("ix_tool_executions_actor_user_id", table_name="tool_executions")
    op.drop_index("ix_tool_executions_approval_request_id", table_name="tool_executions")
    op.drop_index("ix_tool_executions_workflow_run_id", table_name="tool_executions")
    op.drop_index("ix_tool_executions_organization_id", table_name="tool_executions")
    op.drop_table("tool_executions")

    op.drop_constraint("ck_approval_requests_valid_status", "approval_requests", type_="check")
    op.create_check_constraint(
        "ck_approval_requests_valid_status",
        "approval_requests",
        "status IN ('pending', 'approved', 'rejected')",
    )
    op.drop_index("ix_approval_requests_expires_at", table_name="approval_requests")
    op.drop_index("ix_approval_requests_cancelled_by_user_id", table_name="approval_requests")
    op.drop_constraint(
        "fk_approval_requests_cancelled_by_user_id_users",
        "approval_requests",
        type_="foreignkey",
    )
    op.drop_column("approval_requests", "cancelled_at")
    op.drop_column("approval_requests", "cancelled_by_user_id")
    op.drop_column("approval_requests", "expires_at")
    op.drop_column("approval_requests", "payload_hash")

    op.drop_constraint("ck_workflow_runs_valid_status", "workflow_runs", type_="check")
    op.create_check_constraint(
        "ck_workflow_runs_valid_status",
        "workflow_runs",
        "status IN ('pending', 'running', 'awaiting_approval', 'completed', 'rejected', 'failed')",
    )
    op.drop_index("uq_workflow_runs_org_idempotency_key", table_name="workflow_runs")
    op.drop_column("workflow_runs", "idempotency_key")
