"""Tenant-scoped repository for Document records."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext
from app.ingestion.models import Document, DocumentStatus


class DocumentRepository(TenantScopedRepository[Document]):
    """Repository enforcing organization-level isolation on document queries."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=Document)

    async def get_by_content_hash(self, content_sha256: str) -> Document | None:
        """Return an existing document with the same content hash in the active tenant."""
        stmt = self._base_query().where(Document.content_sha256 == content_sha256)
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def list_documents(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: DocumentStatus | None = None,
    ) -> list[Document]:
        """List documents in the active organization with optional status filter."""
        stmt = self._base_query()
        if status_filter is not None:
            stmt = stmt.where(Document.status == status_filter.value)
        stmt = stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.scalars(stmt)
        return list(result.all())
