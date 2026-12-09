"""Pydantic response schemas for document upload and retrieval endpoints."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.ingestion.models import DocumentStage, DocumentStatus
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
