"""Idempotent, stage-tracked document ingestion and zero-downtime re-embedding pipeline."""

import uuid
from datetime import UTC, datetime

import structlog
from fastapi import status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppError, NotFoundError
from app.db.tenant import TenantContext
from app.ingestion.chunker import StructurePreservingChunker
from app.ingestion.extractors import ExtractorRegistry, default_extractor_registry
from app.ingestion.models import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
    DocumentStage,
    DocumentStatus,
)
from app.ingestion.repository import (
    ChunkEmbeddingRepository,
    DocumentChunkRepository,
    DocumentRepository,
)
from app.ingestion.validation import DocumentType
from app.llm.embeddings import EmbeddingProvider
from app.storage.base import StorageBackend
from app.tenants.audit import AuditService

logger = structlog.get_logger("app.ingestion.pipeline")


def _now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class IngestionPipeline:
    """Execute extraction, normalization, chunking, and pgvector embedding per document."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        tenant: TenantContext,
        storage: StorageBackend,
        embedding_provider: EmbeddingProvider,
        extractor_registry: ExtractorRegistry | None = None,
        chunker: StructurePreservingChunker | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._storage = storage
        self._embeddings = embedding_provider
        self._extractors = extractor_registry or default_extractor_registry()
        self._chunker = chunker or StructurePreservingChunker()
        self._doc_repo = DocumentRepository(session=session, tenant=tenant)
        self._chunk_repo = DocumentChunkRepository(session=session, tenant=tenant)
        self._emb_repo = ChunkEmbeddingRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    def _mark_stage(
        self,
        document: Document,
        stage: DocumentStage,
        state: str,
        *,
        extra: dict[str, object] | None = None,
    ) -> None:
        updated = dict(document.stage_statuses)
        entry: dict[str, object] = {"status": state, "updated_at": _now_iso()}
        if extra:
            entry.update(extra)
        updated[stage.value] = entry
        document.stage_statuses = updated
        document.current_stage = stage.value

    async def _record_failure(
        self,
        document: Document,
        stage: DocumentStage,
        error_code: str,
        message: str,
    ) -> None:
        document.status = DocumentStatus.FAILED.value
        document.error_message = message[:1000]
        self._mark_stage(document, stage, "failed", extra={"error_code": error_code})
        self._audit.record(
            action="document.ingestion_failed",
            resource_type="document",
            resource_id=document.id,
            details={"stage": stage.value, "error_code": error_code},
        )
        await self._session.commit()

    async def ingest_document(self, document_id: uuid.UUID) -> Document:
        """Run all ingestion stages idempotently for a stored document."""
        document = await self._doc_repo.get_by_id(document_id)
        if document is None:
            raise NotFoundError("Document not found.")

        document.status = DocumentStatus.PROCESSING.value
        document.error_message = None
        current_stage = DocumentStage.EXTRACTION

        try:
            # Stage 1: Extraction
            self._mark_stage(document, DocumentStage.EXTRACTION, "running")
            raw_bytes = self._storage.read(document.storage_key)
            extracted = self._extractors.extract(DocumentType(document.document_type), raw_bytes)
            self._mark_stage(
                document,
                DocumentStage.EXTRACTION,
                "completed",
                extra={
                    "page_count": extracted.page_count,
                    "needs_ocr": bool(extracted.metadata.get("needs_ocr", False)),
                },
            )

            # Stage 2 & 3: Normalization and Structure-Preserving Chunking
            current_stage = DocumentStage.CHUNKING
            self._mark_stage(document, DocumentStage.NORMALIZATION, "running")
            self._mark_stage(document, DocumentStage.CHUNKING, "running")
            chunk_payloads = self._chunker.chunk_document(extracted)
            if not chunk_payloads:
                raise AppError(
                    "No extractable text was found in the document.",
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    error_code="no_extractable_text",
                )
            self._mark_stage(document, DocumentStage.NORMALIZATION, "completed")
            self._mark_stage(
                document,
                DocumentStage.CHUNKING,
                "completed",
                extra={"chunk_count": len(chunk_payloads)},
            )

            # Stage 4: Embedding Generation and pgvector Persistence
            current_stage = DocumentStage.EMBEDDING
            self._mark_stage(document, DocumentStage.EMBEDDING, "running")
            embed_result = await self._embeddings.embed_texts([c.content for c in chunk_payloads])

            # Idempotently replace prior chunks/embeddings for this document.
            await self._chunk_repo.delete_for_document(document.id)
            await self._session.flush()

            chunk_rows: list[DocumentChunk] = []
            for payload in chunk_payloads:
                row = DocumentChunk(
                    id=uuid.uuid4(),
                    organization_id=self._tenant.organization_id,
                    document_id=document.id,
                    chunk_index=payload.chunk_index,
                    content=payload.content,
                    page_number=payload.page_number,
                    section_title=payload.section_title,
                    char_start=payload.char_start,
                    char_end=payload.char_end,
                    token_estimate=payload.token_estimate,
                    language=payload.language,
                )
                self._chunk_repo.add(row)
                chunk_rows.append(row)
            await self._session.flush()

            for row, vector in zip(chunk_rows, embed_result.vectors, strict=True):
                emb_row = ChunkEmbedding(
                    id=uuid.uuid4(),
                    organization_id=self._tenant.organization_id,
                    document_id=document.id,
                    chunk_id=row.id,
                    embedding_model=embed_result.model_name,
                    embedding_version=embed_result.model_version,
                    embedding_dim=embed_result.dimension,
                    is_active=True,
                    embedding=list(vector),
                )
                self._emb_repo.add(emb_row)

            self._mark_stage(
                document,
                DocumentStage.EMBEDDING,
                "completed",
                extra={
                    "embedding_model": embed_result.model_name,
                    "embedding_version": embed_result.model_version,
                    "embedding_dim": embed_result.dimension,
                    "prompt_tokens": embed_result.prompt_tokens,
                    "estimated_cost_usd": embed_result.estimated_cost_usd,
                },
            )

            merged_meta = dict(document.doc_metadata)
            merged_meta.update(extracted.metadata)
            merged_meta.update(
                {
                    "chunk_count": len(chunk_rows),
                    "languages": sorted({c.language for c in chunk_payloads}),
                    "active_embedding": {
                        "model": embed_result.model_name,
                        "version": embed_result.model_version,
                        "dimension": embed_result.dimension,
                    },
                    "embedding_tokens": embed_result.prompt_tokens,
                    "embedding_cost_usd": embed_result.estimated_cost_usd,
                }
            )
            document.doc_metadata = merged_meta
            document.status = DocumentStatus.READY.value
            document.current_stage = DocumentStage.COMPLETED.value

            self._audit.record(
                action="document.ingested",
                resource_type="document",
                resource_id=document.id,
                details={
                    "chunk_count": len(chunk_rows),
                    "embedding_model": embed_result.model_name,
                    "embedding_version": embed_result.model_version,
                    "embedding_dim": embed_result.dimension,
                    "prompt_tokens": embed_result.prompt_tokens,
                },
            )
            await self._session.commit()
            await self._session.refresh(document)
            return document
        except AppError as exc:
            await self._record_failure(document, current_stage, exc.error_code, exc.message)
            raise
        except Exception as exc:
            logger.exception("document_ingestion_unexpected_error", document_id=str(document.id))
            await self._record_failure(
                document,
                current_stage,
                "ingestion_failed",
                f"Ingestion failed during {current_stage.value}.",
            )
            raise AppError(
                f"Document ingestion failed during {current_stage.value}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="ingestion_failed",
            ) from exc

    async def reembed_document(
        self,
        document_id: uuid.UUID,
        *,
        target_provider: EmbeddingProvider,
    ) -> Document:
        """Compute and atomically activate embeddings for a new model with zero read downtime."""
        document = await self._doc_repo.get_by_id(document_id)
        if document is None:
            raise NotFoundError("Document not found.")

        chunks = await self._chunk_repo.list_for_document(document.id, limit=10_000, offset=0)
        if not chunks:
            raise AppError(
                "Document has no persisted chunks to re-embed.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="document_not_chunked",
            )

        embed_result = await target_provider.embed_texts([chunk.content for chunk in chunks])

        # Stage new embeddings inactive first, then cut over atomically in one transaction.
        await self._emb_repo.delete_for_document_model(
            document.id,
            model_name=embed_result.model_name,
            model_version=embed_result.model_version,
        )
        await self._session.flush()

        for chunk, vector in zip(chunks, embed_result.vectors, strict=True):
            self._emb_repo.add(
                ChunkEmbedding(
                    id=uuid.uuid4(),
                    organization_id=self._tenant.organization_id,
                    document_id=document.id,
                    chunk_id=chunk.id,
                    embedding_model=embed_result.model_name,
                    embedding_version=embed_result.model_version,
                    embedding_dim=embed_result.dimension,
                    is_active=False,
                    embedding=list(vector),
                )
            )
        await self._session.flush()

        await self._emb_repo.activate_model_for_document(
            document.id,
            model_name=embed_result.model_name,
            model_version=embed_result.model_version,
        )

        merged_meta = dict(document.doc_metadata)
        merged_meta["active_embedding"] = {
            "model": embed_result.model_name,
            "version": embed_result.model_version,
            "dimension": embed_result.dimension,
        }
        document.doc_metadata = merged_meta

        self._audit.record(
            action="document.reembedded",
            resource_type="document",
            resource_id=document.id,
            details={
                "chunk_count": len(chunks),
                "embedding_model": embed_result.model_name,
                "embedding_version": embed_result.model_version,
                "embedding_dim": embed_result.dimension,
            },
        )
        await self._session.commit()
        await self._session.refresh(document)
        return document
