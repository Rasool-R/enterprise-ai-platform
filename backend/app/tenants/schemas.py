"""Pydantic schemas for user profile, organization, membership, and audit endpoints."""

import uuid
from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator

from app.auth.roles import OrganizationRole


class CurrentUserResponse(BaseModel):
    """Profile and active tenant context for the authenticated caller."""

    id: uuid.UUID
    email: str
    full_name: str
    is_active: bool
    organization_id: uuid.UUID
    role: OrganizationRole


class OrganizationResponse(BaseModel):
    """Current organization metadata."""

    id: uuid.UUID
    name: str
    slug: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class UpdateOrganizationRequest(BaseModel):
    """Payload for updating organization settings."""

    name: str = Field(min_length=1, max_length=255)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Organization name cannot be blank.")
        return cleaned


class MemberResponse(BaseModel):
    """Organization membership combined with user identity summary."""

    membership_id: uuid.UUID
    user_id: uuid.UUID
    email: str
    full_name: str
    role: OrganizationRole
    is_active: bool
    created_at: datetime


class AddMemberRequest(BaseModel):
    """Payload for adding an existing or new user to the current organization."""

    email: EmailStr
    full_name: str = Field(min_length=1, max_length=255)
    password: str | None = Field(default=None, min_length=8, max_length=128)
    role: OrganizationRole = OrganizationRole.MEMBER

    @field_validator("full_name")
    @classmethod
    def strip_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Full name cannot be blank.")
        return cleaned


class UpdateMemberRequest(BaseModel):
    """Payload for updating a member's role or active status."""

    role: OrganizationRole | None = None
    is_active: bool | None = None

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> Self:
        if self.role is None and self.is_active is None:
            raise ValueError("Provide at least one field to update (role or is_active).")
        return self


class AuditLogResponse(BaseModel):
    """Audit log entry returned to authorized organization reviewers."""

    id: uuid.UUID
    organization_id: uuid.UUID
    actor_user_id: uuid.UUID | None
    action: str
    resource_type: str
    resource_id: str | None
    request_id: str | None
    details: dict[str, Any]
    created_at: datetime
