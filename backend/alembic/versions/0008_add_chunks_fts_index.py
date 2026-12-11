"""Add GIN full-text search index on document_chunks.content for bilingual keyword retrieval.

Revision ID: 0008_chunks_fts_index
Revises: 0007_ingestion_jobs_rls
Create Date: 2026-12-10 15:10:00+00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0008_chunks_fts_index"
down_revision: str | None = "0007_ingestion_jobs_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create a language-agnostic GIN FTS index supporting English and Persian chunks."""
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_fts "
        "ON document_chunks USING gin (to_tsvector('simple'::regconfig, content))"
    )


def downgrade() -> None:
    """Drop the document_chunks GIN full-text search index."""
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_content_fts")
