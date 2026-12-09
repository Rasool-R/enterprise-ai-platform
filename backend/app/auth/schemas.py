"""Pydantic request and response schemas for authentication endpoints."""

import uuid
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from app.auth.roles import OrganizationRole


class RegisterRequest(BaseModel):
    """Payload for registering a new user and initial organization."""

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(min_length=1, max_length=255)
    organization_name: str = Field(min_length=1, max_length=255)
    organization_slug: str = Field(
        min_length=2,
        max_length=100,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    )

    @field_validator("full_name", "organization_name")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class LoginRequest(BaseModel):
    """Payload for authenticating an existing user."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)
    organization_slug: str | None = Field(
        default=None,
        min_length=2,
        max_length=100,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    )


class RefreshRequest(BaseModel):
    """Payload for refreshing an access and refresh token pair."""

    refresh_token: str = Field(min_length=1)


class TokenPairResponse(BaseModel):
    """Issued JWT token pair."""

    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105
    expires_in: int


class AuthUserSummary(BaseModel):
    """Authenticated user profile summary."""

    id: uuid.UUID
    email: str
    full_name: str


class AuthOrganizationSummary(BaseModel):
    """Active organization summary for the issued token scope."""

    id: uuid.UUID
    name: str
    slug: str
    role: OrganizationRole


class AuthResponse(BaseModel):
    """Combined response returned after registration, login, or token refresh."""

    user: AuthUserSummary
    organization: AuthOrganizationSummary
    tokens: TokenPairResponse
