"""Password hashing (Argon2id) and JWT token issuance/verification."""

import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from jwt import InvalidTokenError
from pydantic import BaseModel, ValidationError

from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.core.exceptions import UnauthorizedError

TokenType = Literal["access", "refresh"]

_password_hasher = PasswordHasher()


class TokenPayload(BaseModel):
    """Validated claims carried by platform JWT access and refresh tokens."""

    sub: uuid.UUID
    org_id: uuid.UUID
    role: OrganizationRole
    type: TokenType
    jti: str
    iat: int
    exp: int


def hash_password(plain_text: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain_text)


def verify_password(plain_text: str, hashed_value: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return bool(_password_hasher.verify(hashed_value, plain_text))
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


def needs_password_rehash(hashed_value: str) -> bool:
    """Return True if the stored hash uses outdated Argon2 parameters."""
    return bool(_password_hasher.check_needs_rehash(hashed_value))


@lru_cache(maxsize=1)
def get_dummy_password_hash() -> str:
    """Return a cached Argon2id hash used to normalize timing on unknown emails."""
    return hash_password("constant-time-verification-placeholder")


def _encode_token(
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    role: OrganizationRole,
    kind: TokenType,
    expires_delta: timedelta,
    settings: Settings,
) -> str:
    now = datetime.now(tz=UTC)
    exp = now + expires_delta
    claims = {
        "sub": str(user_id),
        "org_id": str(organization_id),
        "role": role.value,
        "type": kind,
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(
        claims,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


def create_access_token(
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    role: OrganizationRole,
    settings: Settings,
) -> str:
    """Issue a signed JWT access token bound to a user, tenant, and role."""
    return _encode_token(
        user_id=user_id,
        organization_id=organization_id,
        role=role,
        kind="access",
        expires_delta=timedelta(minutes=settings.access_token_expire_minutes),
        settings=settings,
    )


def create_refresh_token(
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    role: OrganizationRole,
    settings: Settings,
) -> str:
    """Issue a signed JWT refresh token bound to a user and tenant."""
    return _encode_token(
        user_id=user_id,
        organization_id=organization_id,
        role=role,
        kind="refresh",
        expires_delta=timedelta(days=settings.refresh_token_expire_days),
        settings=settings,
    )


def decode_token(
    encoded_token: str,
    *,
    settings: Settings,
    expected_type: TokenType | None = None,
) -> TokenPayload:
    """Decode, verify signature/expiry, and validate a JWT payload."""
    try:
        raw_claims = jwt.decode(
            encoded_token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "org_id", "role", "type", "jti", "iat", "exp"]},
        )
        payload = TokenPayload.model_validate(raw_claims)
    except (InvalidTokenError, ValidationError) as exc:
        raise UnauthorizedError("Invalid or expired authentication token.") from exc

    if expected_type is not None and payload.type != expected_type:
        raise UnauthorizedError("Invalid token type.")

    return payload
