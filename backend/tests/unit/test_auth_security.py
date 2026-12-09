"""Unit tests for Argon2id password hashing and JWT verification."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from app.auth.roles import OrganizationRole
from app.auth.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.core.config import Settings
from app.core.exceptions import UnauthorizedError


def test_argon2_password_hash_and_verify() -> None:
    hashed = hash_password("StrongPass123!")
    assert hashed.startswith("$argon2")
    assert verify_password("StrongPass123!", hashed) is True
    assert verify_password("WrongPass123!", hashed) is False
    assert verify_password("StrongPass123!", "not-a-valid-hash") is False


def test_access_and_refresh_token_roundtrip(test_settings: Settings) -> None:
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()

    access = create_access_token(
        user_id=user_id,
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
        settings=test_settings,
    )
    refresh = create_refresh_token(
        user_id=user_id,
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
        settings=test_settings,
    )

    access_payload = decode_token(access, settings=test_settings, expected_type="access")
    assert access_payload.sub == user_id
    assert access_payload.org_id == org_id
    assert access_payload.role == OrganizationRole.ADMIN
    assert access_payload.type == "access"

    refresh_payload = decode_token(refresh, settings=test_settings, expected_type="refresh")
    assert refresh_payload.sub == user_id
    assert refresh_payload.org_id == org_id
    assert refresh_payload.type == "refresh"

    with pytest.raises(UnauthorizedError):
        decode_token(access, settings=test_settings, expected_type="refresh")


def test_decode_token_rejects_expired_and_tampered_tokens(test_settings: Settings) -> None:
    now = datetime.now(tz=UTC)
    expired_claims = {
        "sub": str(uuid.uuid4()),
        "org_id": str(uuid.uuid4()),
        "role": OrganizationRole.MEMBER.value,
        "type": "access",
        "jti": str(uuid.uuid4()),
        "iat": int((now - timedelta(hours=2)).timestamp()),
        "exp": int((now - timedelta(hours=1)).timestamp()),
    }
    expired_token = jwt.encode(
        expired_claims,
        test_settings.jwt_secret_key,
        algorithm=test_settings.jwt_algorithm,
    )

    with pytest.raises(UnauthorizedError):
        decode_token(expired_token, settings=test_settings, expected_type="access")

    wrong_secret_token = jwt.encode(
        {**expired_claims, "exp": int((now + timedelta(hours=1)).timestamp())},
        "completely-different-secret-key-32-chars-minimum",
        algorithm=test_settings.jwt_algorithm,
    )
    with pytest.raises(UnauthorizedError):
        decode_token(wrong_secret_token, settings=test_settings, expected_type="access")
