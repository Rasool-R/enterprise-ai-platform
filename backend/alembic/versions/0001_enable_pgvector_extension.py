"""Enable pgvector extension.

Revision ID: 0001_enable_pgvector
Revises:
Create Date: 2026-12-06 00:00:00+00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0001_enable_pgvector"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Ensure the pgvector extension is available in the database."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    """Remove the pgvector extension when rolling back the baseline."""
    op.execute("DROP EXTENSION IF EXISTS vector")
