"""Tenant-scoped dense vector retriever backed by PostgreSQL pgvector."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pgvector.sqlalchemy import Vector
from sqlalchemy import Float, bindparam, case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.tenant import TenantContext
from app.ingestion.models import ChunkEmbedding, Document, DocumentChunk, DocumentStatus


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Single retrieved chunk paired with document provenance and cosine similarity."""

    document_id: uuid.UUID
    filename: str
    chunk_id: uuid.UUID
    chunk_index: int
    content: str
    page_number: int
    section_title: str | None
    char_start: int
    char_end: int
    score: float


class ChunkRetriever(Protocol):
    """Interface implemented by dense or hybrid retrievers."""

    async def retrieve(
        self,
        *,
        query_vector: Sequence[float],
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        top_k: int,
        min_score: float,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedChunk]:
        """Return tenant-scoped chunks ordered by descending relevance score."""
        ...


class PgVectorDenseRetriever:
    """Dense cosine-similarity retriever over active tenant embeddings in pgvector."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        self._session = session
        self._tenant = tenant

    async def retrieve(
        self,
        *,
        query_vector: Sequence[float],
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        top_k: int,
        min_score: float,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedChunk]:
        """Query active pgvector embeddings strictly within the active organization."""
        if not query_vector or top_k <= 0:
            return []

        raw_distance = ChunkEmbedding.embedding.op("<=>", return_type=Float)(
            bindparam("query_vector", value=list(query_vector), type_=Vector())
        )
        # Guard against cross-dimension comparison if inactive vectors of another model exist.
        distance_expr = case(
            (ChunkEmbedding.embedding_dim == embedding_dim, raw_distance),
            else_=2.0,
        ).label("distance")

        stmt = (
            select(DocumentChunk, Document.filename, distance_expr)
            .join(ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                ChunkEmbedding.organization_id == self._tenant.organization_id,
                DocumentChunk.organization_id == self._tenant.organization_id,
                Document.organization_id == self._tenant.organization_id,
                ChunkEmbedding.is_active.is_(True),
                ChunkEmbedding.embedding_model == embedding_model,
                ChunkEmbedding.embedding_version == embedding_version,
                ChunkEmbedding.embedding_dim == embedding_dim,
                Document.status == DocumentStatus.READY.value,
            )
            .order_by(distance_expr.asc(), DocumentChunk.chunk_index.asc())
            .limit(top_k)
        )

        if document_ids:
            stmt = stmt.where(Document.id.in_(list(document_ids)))

        rows = (await self._session.execute(stmt)).all()
        results: list[RetrievedChunk] = []
        for chunk, filename, raw_dist in rows:
            similarity = round(1.0 - float(raw_dist), 6)
            if similarity < min_score:
                continue
            results.append(
                RetrievedChunk(
                    document_id=chunk.document_id,
                    filename=str(filename),
                    chunk_id=chunk.id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    score=similarity,
                )
            )
        return results
