"""Security unit and ASGI tests for rate limiting, RBAC privacy guards, and retention."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.core.exceptions import ConflictError, ForbiddenError
from app.core.rate_limit import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    classify_rate_limit_tier,
)
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.main import create_app
from app.privacy.schemas import OrganizationDeleteRequest
from app.privacy.service import PrivacyAndRetentionService
from app.storage.local import LocalStorageBackend
from app.tenants.models import Organization
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider, FakeReadinessChecker


class _BrokenRedisClient:
    async def eval(self, *_args: Any, **_kwargs: Any) -> Any:
        raise ConnectionError("Redis unavailable")

    async def aclose(self) -> None:
        return None


class _FakeOrgEraseSession:
    def __init__(self, org: Organization, storage_keys: list[str]) -> None:
        self._org = org
        self._storage_keys = storage_keys
        self.deleted_entities: list[object] = []
        self.committed = 0

    async def get(self, model: type[object], ident: object) -> object | None:
        if model is Organization and ident == self._org.id:
            return self._org
        return None

    async def scalars(self, _stmt: object) -> Any:
        keys = self._storage_keys

        class _Res:
            def all(self) -> list[str]:
                return list(keys)

        return _Res()

    async def scalar(self, _stmt: object) -> int:
        return 3

    async def delete(self, entity: object) -> None:
        self.deleted_entities.append(entity)

    async def commit(self) -> None:
        self.committed += 1


async def test_in_memory_rate_limiter_enforces_quota_and_clears_prefix() -> None:
    limiter = InMemoryRateLimiter()
    first = await limiter.check(key="rl:ai:org:abc:user:u1", limit=2, window_seconds=60)
    second = await limiter.check(key="rl:ai:org:abc:user:u1", limit=2, window_seconds=60)
    third = await limiter.check(key="rl:ai:org:abc:user:u1", limit=2, window_seconds=60)

    assert first.allowed is True
    assert first.remaining == 1
    assert second.allowed is True
    assert second.remaining == 0
    assert third.allowed is False
    assert third.remaining == 0
    assert third.reset_after_seconds >= 1

    cleared = await limiter.clear_prefix("org:abc")
    assert cleared == 1

    after_clear = await limiter.check(key="rl:ai:org:abc:user:u1", limit=2, window_seconds=60)
    assert after_clear.allowed is True


async def test_redis_rate_limiter_respects_fail_open_and_fail_closed() -> None:
    open_limiter = RedisRateLimiter(
        redis_url="redis://localhost:6379/0",
        fail_open=True,
        client=_BrokenRedisClient(),
    )
    open_res = await open_limiter.check(key="rl:default:ip:1.2.3.4", limit=10, window_seconds=60)
    assert open_res.allowed is True

    closed_limiter = RedisRateLimiter(
        redis_url="redis://localhost:6379/0",
        fail_open=False,
        client=_BrokenRedisClient(),
    )
    closed_res = await closed_limiter.check(key="rl:default:ip:1.2.3.4", limit=10, window_seconds=60)
    assert closed_res.allowed is False
    assert closed_res.remaining == 0


def test_classify_rate_limit_tiers(test_settings: Settings) -> None:
    assert classify_rate_limit_tier("/api/v1/auth/login", test_settings)[0] == "auth"
    assert classify_rate_limit_tier("/api/v1/rag/query", test_settings)[0] == "ai"
    assert classify_rate_limit_tier("/api/v1/workflows/runs", test_settings)[0] == "ai"
    assert classify_rate_limit_tier("/api/v1/analysis/contracts/expiring", test_settings)[0] == "ai"
    assert classify_rate_limit_tier("/api/v1/documents", test_settings)[0] == "default"


async def test_rate_limit_middleware_blocks_burst_and_exempts_health_endpoints(
    tmp_path: Path,
) -> None:
    strict_settings = Settings(
        environment="test",
        debug=False,
        log_level="WARNING",
        jwt_secret_key="test-jwt-secret-key-at-least-32-characters-long",
        storage_local_root=str(tmp_path / "rl_storage"),
        rate_limit_enabled=True,
        rate_limit_backend="memory",
        rate_limit_window_seconds=60,
        rate_limit_auth_per_window=2,
        rate_limit_ai_per_window=2,
        rate_limit_default_per_window=2,
    )
    strict_app = create_app(
        settings=strict_settings,
        readiness_checker=FakeReadinessChecker(ready=True),
        storage_backend=LocalStorageBackend(tmp_path / "rl_storage"),
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=FakeLLMProvider(),
        rate_limiter=InMemoryRateLimiter(),
    )

    try:
        transport = ASGITransport(app=strict_app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Exempt health endpoint never triggers 429 even across bursts.
            for _ in range(5):
                health = await client.get("/health")
                assert health.status_code == 200

            # Protected/API endpoint allows 2 requests then returns 429 with Retry-After.
            for expected_rem in ("1", "0"):
                resp = await client.get(
                    "/api/v1/documents",
                    headers={"X-Forwarded-For": "203.0.113.10"},
                )
                assert resp.status_code == 401
                assert resp.headers["X-RateLimit-Limit"] == "2"
                assert resp.headers["X-RateLimit-Remaining"] == expected_rem

            blocked = await client.get(
                "/api/v1/documents",
                headers={"X-Forwarded-For": "203.0.113.10"},
            )
            assert blocked.status_code == 429
            assert blocked.json()["error_code"] == "rate_limit_exceeded"
            assert int(blocked.headers["Retry-After"]) >= 1
            assert blocked.headers["X-RateLimit-Remaining"] == "0"

            # Different client IP has an isolated bucket.
            other_ip = await client.get(
                "/api/v1/documents",
                headers={"X-Forwarded-For": "203.0.113.99"},
            )
            assert other_ip.status_code == 401
    finally:
        await strict_app.state.db_engine.dispose()


async def test_privacy_routes_enforce_rbac_and_expose_retention_policy(app: FastAPI) -> None:
    org_id = uuid.uuid4()
    admin_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
    )
    member_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.MEMBER,
    )

    async def _noop_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, object())

    app.dependency_overrides[get_db_session] = _noop_session

    # Member can read retention policy, but cannot purge or delete organization.
    async def _member() -> TenantContext:
        return member_ctx

    app.dependency_overrides[get_tenant_context] = _member
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        policy = await client.get("/api/v1/organizations/current/retention")
        assert policy.status_code == 200
        body = policy.json()
        assert body["audit_logs_days"] == 365
        assert body["conversations_days"] == 90
        assert len(body["implemented_rights"]) >= 4
        assert len(body["not_yet_implemented_rights"]) >= 2

        purge_denied = await client.post(
            "/api/v1/organizations/current/retention/purge",
            json={"dry_run": True},
        )
        assert purge_denied.status_code == 403

    # Admin cannot delete the entire organization (owner-only).
    async def _admin() -> TenantContext:
        return admin_ctx

    app.dependency_overrides[get_tenant_context] = _admin
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        org_del_denied = await client.request(
            "DELETE",
            "/api/v1/organizations/current",
            json={"confirm_slug": "acme"},
        )
        assert org_del_denied.status_code == 403


async def test_organization_erasure_validates_slug_removes_binaries_and_clears_cache(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    storage = LocalStorageBackend(tmp_path / "erase_storage")
    limiter = InMemoryRateLimiter()
    org = Organization(id=uuid.uuid4(), name="Acme Corp", slug="acme-corp", is_active=True)
    key_1 = f"{org.id}/{uuid.uuid4()}/original.txt"
    key_2 = f"{org.id}/{uuid.uuid4()}/original.pdf"
    storage.save(key_1, b"doc 1")
    storage.save(key_2, b"%PDF-1.4 doc 2")
    await limiter.check(key=f"rl:ai:org:{org.id}:user:u1", limit=10, window_seconds=60)

    owner_tenant = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org.id,
        role=OrganizationRole.OWNER,
    )
    fake_session = _FakeOrgEraseSession(org=org, storage_keys=[key_1, key_2])
    service = PrivacyAndRetentionService(
        session=cast(AsyncSession, fake_session),
        tenant=owner_tenant,
        settings=test_settings,
        storage=storage,
        rate_limiter=limiter,
    )

    with pytest.raises(ConflictError):
        await service.delete_current_organization(OrganizationDeleteRequest(confirm_slug="wrong-slug"))
    assert storage.exists(key_1) is True

    result = await service.delete_current_organization(OrganizationDeleteRequest(confirm_slug="acme-corp"))
    assert result.deleted is True
    assert result.documents_deleted == 2
    assert result.storage_files_deleted == 2
    assert result.cache_keys_cleared == 1
    assert fake_session.committed == 1
    assert storage.exists(key_1) is False
    assert storage.exists(key_2) is False

    # Non-owner role is rejected at the service layer as defense in depth.
    admin_service = PrivacyAndRetentionService(
        session=cast(AsyncSession, fake_session),
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=org.id,
            role=OrganizationRole.ADMIN,
        ),
        settings=test_settings,
        storage=storage,
        rate_limiter=limiter,
    )
    with pytest.raises(ForbiddenError):
        await admin_service.delete_current_organization(OrganizationDeleteRequest(confirm_slug="acme-corp"))
