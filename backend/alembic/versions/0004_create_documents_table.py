"""Create documents table with content-hash deduplication and PostgreSQL RLS.

Revision ID: 0004_documents_rls
Revises: 0003_audit_logs_rls
Create Date: 2026-12-09 16:40:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from app.db.rls import disable_tenant_rls_statements, enable_tenant_rls_statements
from sqlalchemy.dialects import postgresql

revision: str = "0004_documents_rls"
down_revision: str | None = "0003_audit_logs_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the tenant-scoped documents table and enable PostgreSQL RLS."""
    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("uploaded_by_user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("document_type", sa.String(length=16), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'uploaded'"),
        ),
        sa.Column(
            "current_stage",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'upload'"),
        ),
        sa.Column(
            "stage_statuses",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "doc_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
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
        sa.PrimaryKeyConstraint("id", name="pk_documents"),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_documents_organization_id_organizations",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["uploaded_by_user_id"],
            ["users.id"],
            name="fk_documents_uploaded_by_user_id_users",
            ondelete="SET NULL",
        ),
        sa.UniqueConstraint("storage_key", name="uq_documents_storage_key"),
        sa.UniqueConstraint(
            "organization_id",
            "content_sha256",
            name="uq_documents_org_content_sha256",
        ),
        sa.CheckConstraint(
            "document_type IN ('pdf', 'docx', 'xlsx', 'csv', 'txt')",
            name="ck_documents_valid_document_type",
        ),
        sa.CheckConstraint(
            "status IN ('uploaded', 'processing', 'ready', 'failed')",
            name="ck_documents_valid_status",
        ),
        sa.CheckConstraint(
            "current_stage IN ('upload', 'extraction', 'normalization', "
            "'chunking', 'embedding', 'completed')",
            name="ck_documents_valid_stage",
        ),
    )

    op.create_index("ix_documents_organization_id", "documents", ["organization_id"])
    op.create_index("ix_documents_uploaded_by_user_id", "documents", ["uploaded_by_user_id"])
    op.create_index("ix_documents_content_sha256", "documents", ["content_sha256"])
    op.create_index("ix_documents_org_status", "documents", ["organization_id", "status"])

    for statement in enable_tenant_rls_statements("documents"):
        op.execute(statement)


def downgrade() -> None:
    """Disable PostgreSQL RLS and drop the documents table."""
    for statement in disable_tenant_rls_statements("documents"):
        op.execute(statement)

    op.drop_index("ix_documents_org_status", table_name="documents")
    op.drop_index("ix_documents_content_sha256", table_name="documents")
    op.drop_index("ix_documents_uploaded_by_user_id", table_name="documents")
    op.drop_index("ix_documents_organization_id", table_name="documents")
    op.drop_table("documents")
