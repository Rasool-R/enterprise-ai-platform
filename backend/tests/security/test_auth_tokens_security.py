"""Security tests for JWT validation, tampered tokens, and route auth coverage."""

import base64
import json
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import jwt
from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.auth.security import create_access_token, create_refresh_token
from app.core.config import Settings
from fastapi import FastAPI
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from httpx import AsyncClient

_PUBLIC_PATHS: frozenset[str] = frozenset(
    {
        "/health",
        "/ready",
        "/metrics",
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/auth/refresh",
        "/openapi.json",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
    }
)


def _b64url(data: dict[str, object]) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _collect_dependency_calls(dependant: Dependant) -> set[object]:
    calls: set[object] = set()
    if dependant.call is not None:
        calls.add(dependant.call)
    for sub in dependant.dependencies:
        calls.update(_collect_dependency_calls(sub))
    return calls


def _iter_api_routes(
    routes: Iterable[object],
) -> list[tuple[str, APIRoute, Dependant]]:
    collected: list[tuple[str, APIRoute, Dependant]] = []
    for route in routes:
        if isinstance(route, APIRoute):
            collected.append((route.path, route, route.dependant))
            continue

        effective_contexts_fn = getattr(route, "effective_route_contexts", None)
        if callable(effective_contexts_fn):
            for ctx in effective_contexts_fn():
                original = getattr(ctx, "original_route", None)
                if not isinstance(original, APIRoute):
                    continue
                full_path = str(
                    getattr(ctx, "path_format", None) or getattr(ctx, "path", None) or original.path
                )
                ctx_dependant = getattr(ctx, "dependant", None)
                resolved_dependant = (
                    ctx_dependant if isinstance(ctx_dependant, Dependant) else original.dependant
                )
                collected.append((full_path, original, resolved_dependant))
    return collected


def test_all_non_public_routes_enforce_tenant_authentication(app: FastAPI) -> None:
    protected_routes = [
        (full_path, route, dependant)
        for full_path, route, dependant in _iter_api_routes(app.routes)
        if full_path not in _PUBLIC_PATHS
    ]
    assert protected_routes

    for full_path, route, dependant in protected_routes:
        calls = _collect_dependency_calls(dependant)
        assert (
            get_tenant_context in calls
        ), f"Protected route {route.methods} {full_path} is missing get_tenant_context."


async def test_protected_endpoints_reject_missing_and_malformed_auth_headers(
    client: AsyncClient,
) -> None:
    bad_headers: list[dict[str, str]] = [
        {},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer not-a-jwt"},
        {"Authorization": "Bearer a.b.c"},
    ]
    for headers in bad_headers:
        response = await client.get("/api/v1/users/me", headers=headers)
        assert response.status_code == 401
        assert response.json()["error_code"] == "unauthorized"


async def test_protected_endpoint_rejects_unsigned_alg_none_token(client: AsyncClient) -> None:
    now = datetime.now(tz=UTC)
    header = _b64url({"alg": "none", "typ": "JWT"})
    payload = _b64url(
        {
            "sub": str(uuid.uuid4()),
            "org_id": str(uuid.uuid4()),
            "role": OrganizationRole.OWNER.value,
            "type": "access",
            "jti": str(uuid.uuid4()),
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(hours=1)).timestamp()),
        }
    )
    unsigned_token = f"{header}.{payload}."

    response = await client.get(
        "/api/v1/users/me",
        headers={"Authorization": f"Bearer {unsigned_token}"},
    )
    assert response.status_code == 401


async def test_protected_endpoint_rejects_tampered_wrong_secret_expired_and_refresh_tokens(
    client: AsyncClient,
    test_settings: Settings,
) -> None:
    valid_access = create_access_token(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
        settings=test_settings,
    )
    # Tamper payload to elevate role while keeping original signature.
    header_b64, payload_b64, sig_b64 = valid_access.split(".")
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    claims = json.loads(base64.urlsafe_b64decode(padded))
    claims["role"] = OrganizationRole.OWNER.value
    tampered_token = f"{header_b64}.{_b64url(claims)}.{sig_b64}"

    tampered_resp = await client.get(
        "/api/v1/users/me",
        headers={"Authorization": f"Bearer {tampered_token}"},
    )
    assert tampered_resp.status_code == 401

    now = datetime.now(tz=UTC)
    wrong_secret_token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "org_id": str(uuid.uuid4()),
            "role": OrganizationRole.OWNER.value,
            "type": "access",
            "jti": str(uuid.uuid4()),
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(hours=1)).timestamp()),
        },
        "attacker-controlled-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    wrong_secret_resp = await client.get(
        "/api/v1/users/me",
        headers={"Authorization": f"Bearer {wrong_secret_token}"},
    )
    assert wrong_secret_resp.status_code == 401

    expired_token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "org_id": str(uuid.uuid4()),
            "role": OrganizationRole.OWNER.value,
            "type": "access",
            "jti": str(uuid.uuid4()),
            "iat": int((now - timedelta(hours=2)).timestamp()),
            "exp": int((now - timedelta(minutes=5)).timestamp()),
        },
        test_settings.jwt_secret_key,
        algorithm=test_settings.jwt_algorithm,
    )
    expired_resp = await client.get(
        "/api/v1/users/me",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert expired_resp.status_code == 401

    refresh_token = create_refresh_token(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.OWNER,
        settings=test_settings,
    )
    refresh_as_access_resp = await client.get(
        "/api/v1/users/me",
        headers={"Authorization": f"Bearer {refresh_token}"},
    )
    assert refresh_as_access_resp.status_code == 401


async def test_protected_endpoint_rejects_token_with_missing_claims(
    client: AsyncClient,
    test_settings: Settings,
) -> None:
    now = datetime.now(tz=UTC)
    missing_org_token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "role": OrganizationRole.OWNER.value,
            "type": "access",
            "jti": str(uuid.uuid4()),
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(hours=1)).timestamp()),
        },
        test_settings.jwt_secret_key,
        algorithm=test_settings.jwt_algorithm,
    )
    response = await client.get(
        "/api/v1/users/me",
        headers={"Authorization": f"Bearer {missing_org_token}"},
    )
    assert response.status_code == 401
