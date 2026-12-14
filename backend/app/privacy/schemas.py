"""Pydantic schemas for data retention policies, purges, and complete erasure responses."""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class OrganizationDeleteRequest(BaseModel):
    """Explicit confirmation payload required to erase an entire organization."""

    confirm_slug: str = Field(min_length=1, max_length=128)

    @field_validator("confirm_slug")
    @classmethod
    def normalize_slug(cls, value: str) -> str:
        return value.strip().lower()


class UserDeletionResponse(BaseModel):
    """Confirmation payload returned after complete user erasure."""

    user_id: uuid.UUID
    deleted: bool
    memberships_removed: int
    conversations_deleted: int
    cache_keys_cleared: int


class OrganizationDeletionResponse(BaseModel):
    """Confirmation payload returned after complete organization and binary erasure."""

    organization_id: uuid.UUID
    deleted: bool
    documents_deleted: int
    storage_files_deleted: int
    chunks_deleted: int
    conversations_deleted: int
    workflows_deleted: int
    cache_keys_cleared: int


class RetentionPolicyResponse(BaseModel):
    """Active retention periods and explicit GDPR-style capability transparency."""

    organization_id: uuid.UUID
    audit_logs_days: int
    conversations_days: int
    workflow_runs_days: int
    ingestion_jobs_days: int
    implemented_rights: list[str]
    not_yet_implemented_rights: list[str]


class RetentionPurgeRequest(BaseModel):
    """Request parameters for executing or simulating a tenant data retention purge."""

    dry_run: bool = False


class RetentionPurgeResponse(BaseModel):
    """Counts of expired records identified or purged under active retention windows."""

    organization_id: uuid.UUID
    dry_run: bool
    executed_at: datetime
    conversations_purged: int
    workflow_runs_purged: int
    ingestion_jobs_purged: int
    audit_logs_purged: int
