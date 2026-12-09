"""ORM models for tenant-scoped documents, chunks, and pgvector embeddings."""

import uuid
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.tenant import TenantEntity
from app.ingestion.validation import DocumentType


class DocumentStatus(StrEnum):
    """Overall ingestion lifecycle status of a document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class DocumentStage(StrEnum):
    """Discrete, idempotent ingestion pipeline stages."""

    UPLOAD = "upload"
    EXTRACTION = "extraction"
    NORMALIZATION = "normalization"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    COMPLETED = "completed"


_VALID_TYPES_SQL = ", ".join(f"'{t.value}'" for t in DocumentType)
_VALID_STATUSES_SQL = ", ".join(f"'{s.value}'" for s in DocumentStatus)
_VALID_STAGES_SQL = ", ".join(f"'{st.value}'" for st in DocumentStage)


class Document(TenantEntity):
    """Tenant-isolated document record tracking raw storage and ingestion progress."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "content_sha256",
            name="uq_documents_org_content_sha256",
        ),
        CheckConstraint(f"document_type IN ({_VALID_TYPES_SQL})", name="valid_document_type"),
        CheckConstraint(f"status IN ({_VALID_STATUSES_SQL})", name="valid_status"),
        CheckConstraint(f"current_stage IN ({_VALID_STAGES_SQL})", name="valid_stage"),
        Index("ix_documents_org_status", "organization_id", "status"),
    )

    uploaded_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    document_type: Mapped[str] = mapped_column(String(16), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=DocumentStatus.UPLOADED.value,
        server_default=text("'uploaded'"),
    )
    current_stage: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=DocumentStage.UPLOAD.value,
        server_default=text("'upload'"),
    )
    stage_statuses: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class DocumentChunk(TenantEntity):
    """Structure-preserving text chunk with exact citation coordinates."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_idx"),
        Index("ix_document_chunks_org_doc", "organization_id", "document_id"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    section_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    token_estimate: Mapped[int] = mapped_column(Integer, nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False)


class ChunkEmbedding(TenantEntity):
    """Dense vector embedding with model provenance enabling zero-downtime re-embedding."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        UniqueConstraint(
            "chunk_id",
            "embedding_model",
            "embedding_version",
            name="uq_chunk_embeddings_chunk_model_ver",
        ),
        Index(
            "ix_chunk_embeddings_org_active_model",
            "organization_id",
            "is_active",
            "embedding_model",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    embedding_version: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(), nullable=False)
