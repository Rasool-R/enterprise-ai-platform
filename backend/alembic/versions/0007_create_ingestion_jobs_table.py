"""Create ingestion_jobs table with PostgreSQL tenant Row-Level Security.

Revision ID: 0007_ingestion_jobs_rls
Revises: 0006_workflows_approvals_rls
Create Date: 2026-12-10 14:30:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from app.db.rls import disable_tenant_rls_statements, enable_tenant_rls_statements
from sqlalchemy.dialects import postgresql

revision: str = "0007_ingestion_jobs_rls"
down_revision: str | None = "0006_workflows_approvals_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the tenant-scoped ingestion_jobs table and enable PostgreSQL RLS."""
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("requested_by_user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("celery_task_id", sa.String(length=128), nullable=True),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'queued'"),
        ),
        sa.Column(
            "attempt_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "max_retries",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("3"),
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "result_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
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
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_jobs"),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_ingestion_jobs_organization_id_organizations",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_ingestion_jobs_document_id_documents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["requested_by_user_id"],
            ["users.id"],
            name="fk_ingestion_jobs_requested_by_user_id_users",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'retrying', 'succeeded', 'failed')",
            name="ck_ingestion_jobs_valid_status",
        ),
    )

    op.create_index("ix_ingestion_jobs_organization_id", "ingestion_jobs", ["organization_id"])
    op.create_index("ix_ingestion_jobs_document_id", "ingestion_jobs", ["document_id"])
    op.create_index(
        "ix_ingestion_jobs_requested_by_user_id",
        "ingestion_jobs",
        ["requested_by_user_id"],
    )
    op.create_index("ix_ingestion_jobs_celery_task_id", "ingestion_jobs", ["celery_task_id"])
    op.create_index(
        "ix_ingestion_jobs_org_status",
        "ingestion_jobs",
        ["organization_id", "status"],
    )
    op.create_index(
        "ix_ingestion_jobs_org_doc",
        "ingestion_jobs",
        ["organization_id", "document_id"],
    )

    for statement in enable_tenant_rls_statements("ingestion_jobs"):
        op.execute(statement)


def downgrade() -> None:
    """Disable PostgreSQL RLS and drop the ingestion_jobs table."""
    for statement in disable_tenant_rls_statements("ingestion_jobs"):
        op.execute(statement)

    op.drop_index("ix_ingestion_jobs_org_doc", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_org_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_celery_task_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_requested_by_user_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_document_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_organization_id", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
