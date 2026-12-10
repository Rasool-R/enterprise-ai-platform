"""Tenant-scoped repositories for documents, chunks, embeddings, and ingestion jobs."""

import uuid

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext
from app.ingestion.models import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
    DocumentStatus,
    IngestionJob,
    IngestionJobStatus,
)

_ACTIVE_JOB_STATUSES: tuple[str, ...] = (
    IngestionJobStatus.QUEUED.value,
    IngestionJobStatus.RUNNING.value,
    IngestionJobStatus.RETRYING.value,
)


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


class DocumentChunkRepository(TenantScopedRepository[DocumentChunk]):
    """Tenant-scoped repository for document chunks."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=DocumentChunk)

    async def list_for_document(
        self,
        document_id: uuid.UUID,
        *,
        limit: int = 200,
        offset: int = 0,
    ) -> list[DocumentChunk]:
        """List chunks belonging to one document in reading order."""
        stmt = (
            self._base_query()
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.scalars(stmt)
        return list(result.all())

    async def count_for_document(self, document_id: uuid.UUID) -> int:
        """Count persisted chunks for one document within the active tenant."""
        stmt = select(func.count(DocumentChunk.id)).where(
            DocumentChunk.organization_id == self._tenant.organization_id,
            DocumentChunk.document_id == document_id,
        )
        result = await self._session.scalars(stmt)
        return int(result.one())

    async def delete_for_document(self, document_id: uuid.UUID) -> None:
        """Remove all chunks (and cascaded embeddings) for a document within the tenant."""
        stmt = delete(DocumentChunk).where(
            DocumentChunk.organization_id == self._tenant.organization_id,
            DocumentChunk.document_id == document_id,
        )
        await self._session.execute(stmt)


class ChunkEmbeddingRepository(TenantScopedRepository[ChunkEmbedding]):
    """Tenant-scoped repository for chunk vector embeddings and zero-downtime cutovers."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=ChunkEmbedding)

    async def list_for_document(
        self,
        document_id: uuid.UUID,
        *,
        active_only: bool = True,
    ) -> list[ChunkEmbedding]:
        """List embeddings for one document within the active tenant."""
        stmt = self._base_query().where(ChunkEmbedding.document_id == document_id)
        if active_only:
            stmt = stmt.where(ChunkEmbedding.is_active.is_(True))
        result = await self._session.scalars(stmt)
        return list(result.all())

    async def delete_for_document_model(
        self,
        document_id: uuid.UUID,
        *,
        model_name: str,
        model_version: str,
    ) -> None:
        """Delete embeddings for one specific (document, model, version) combination."""
        stmt = delete(ChunkEmbedding).where(
            ChunkEmbedding.organization_id == self._tenant.organization_id,
            ChunkEmbedding.document_id == document_id,
            ChunkEmbedding.embedding_model == model_name,
            ChunkEmbedding.embedding_version == model_version,
        )
        await self._session.execute(stmt)

    async def activate_model_for_document(
        self,
        document_id: uuid.UUID,
        *,
        model_name: str,
        model_version: str,
    ) -> None:
        """Atomically switch active embeddings for a document to the target model/version."""
        deactivate_stmt = (
            update(ChunkEmbedding)
            .where(
                ChunkEmbedding.organization_id == self._tenant.organization_id,
                ChunkEmbedding.document_id == document_id,
                ChunkEmbedding.is_active.is_(True),
            )
            .values(is_active=False)
        )
        activate_stmt = (
            update(ChunkEmbedding)
            .where(
                ChunkEmbedding.organization_id == self._tenant.organization_id,
                ChunkEmbedding.document_id == document_id,
                ChunkEmbedding.embedding_model == model_name,
                ChunkEmbedding.embedding_version == model_version,
            )
            .values(is_active=True)
        )
        await self._session.execute(deactivate_stmt)
        await self._session.execute(activate_stmt)


class IngestionJobRepository(TenantScopedRepository[IngestionJob]):
    """Tenant-scoped repository for asynchronous document ingestion jobs."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=IngestionJob)

    async def get_active_for_document(self, document_id: uuid.UUID) -> IngestionJob | None:
        """Return an in-flight (queued, running, or retrying) job for a document if present."""
        stmt = (
            self._base_query()
            .where(
                IngestionJob.document_id == document_id,
                IngestionJob.status.in_(_ACTIVE_JOB_STATUSES),
            )
            .order_by(IngestionJob.created_at.desc())
            .limit(1)
        )
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def list_for_document(
        self,
        document_id: uuid.UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[IngestionJob]:
        """List ingestion jobs for one document ordered newest first."""
        stmt = (
            self._base_query()
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.scalars(stmt)
        return list(result.all())

    async def list_jobs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status_filter: IngestionJobStatus | None = None,
    ) -> list[IngestionJob]:
        """List background ingestion jobs for the active organization."""
        stmt = self._base_query()
        if status_filter is not None:
            stmt = stmt.where(IngestionJob.status == status_filter.value)
        stmt = stmt.order_by(IngestionJob.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.scalars(stmt)
        return list(result.all())
