"""Pydantic response schemas for documents, chunks, deletion, and background jobs."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.ingestion.models import DocumentStage, DocumentStatus, IngestionJobStatus
from app.ingestion.validation import DocumentType


class DocumentResponse(BaseModel):
    """Metadata and stage tracking status for an ingested document."""

    id: uuid.UUID
    organization_id: uuid.UUID
    uploaded_by_user_id: uuid.UUID | None
    filename: str
    content_type: str
    document_type: DocumentType
    size_bytes: int
    content_sha256: str
    status: DocumentStatus
    current_stage: DocumentStage
    stage_statuses: dict[str, Any]
    doc_metadata: dict[str, Any]
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class DocumentChunkResponse(BaseModel):
    """Verifiable chunk text and citation coordinates returned for inspection."""

    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    page_number: int
    section_title: str | None
    char_start: int
    char_end: int
    token_estimate: int
    language: str


class DocumentDeletionResponse(BaseModel):
    """Confirmation payload returned after complete tenant-scoped document deletion."""

    document_id: uuid.UUID
    deleted: bool
    chunks_deleted: int
    storage_deleted: bool


class IngestionJobResponse(BaseModel):
    """Status, retry tracking, and outcome summary for a background ingestion job."""

    id: uuid.UUID
    organization_id: uuid.UUID
    document_id: uuid.UUID
    requested_by_user_id: uuid.UUID | None
    celery_task_id: str | None
    status: IngestionJobStatus
    attempt_count: int
    max_retries: int
    started_at: datetime | None
    completed_at: datetime | None
    error_code: str | None
    error_message: str | None
    result_summary: dict[str, Any]
    created_at: datetime
    updated_at: datetime
