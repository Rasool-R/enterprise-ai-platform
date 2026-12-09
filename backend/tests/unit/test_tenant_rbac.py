"""Unit tests for RBAC dependencies, tenant-scoped repository, and RLS SQL helpers."""

import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, cast

import pytest
from app.api.dependencies import get_tenant_context, require_permission, require_roles
from app.auth.roles import OrganizationRole, Permission
from app.auth.security import create_access_token, create_refresh_token
from app.core.config import Settings
from app.core.exceptions import ForbiddenError
from app.db.rls import disable_tenant_rls_statements, enable_tenant_rls_statements
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.tenants.models import Membership
from app.tenants.repository import MembershipRepository
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


class _FakeSession:
    """Minimal async session double for testing auth dependencies and repositories."""

    def __init__(self, scalar_result: object = None) -> None:
        self.scalar_result = scalar_result
        self.executed: list[tuple[str, dict[str, Any] | None]] = []
        self.added: list[object] = []

    async def scalar(self, _stmt: object) -> object:
        return self.scalar_result

    async def execute(
        self,
        stmt: object,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.executed.append((str(stmt), params))

    def add(self, entity: object) -> None:
        self.added.append(entity)


def _mount_rbac_test_routes(app: FastAPI) -> None:
    @app.get("/_test/me")
    async def _me(
        tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    ) -> dict[str, str]:
        return {
            "user_id": str(tenant.user_id),
            "organization_id": str(tenant.organization_id),
            "role": tenant.role.value,
        }

    @app.get("/_test/admin-only")
    async def _admin_only(
        tenant: Annotated[TenantContext, Depends(require_permission(Permission.MEMBERS_MANAGE))],
    ) -> dict[str, str]:
        return {"role": tenant.role.value}

    @app.get("/_test/owner-only")
    async def _owner_only(
        tenant: Annotated[TenantContext, Depends(require_roles(OrganizationRole.OWNER))],
    ) -> dict[str, str]:
        return {"role": tenant.role.value}


async def test_protected_route_rejects_missing_and_refresh_tokens(
    app: FastAPI,
    test_settings: Settings,
) -> None:
    _mount_rbac_test_routes(app)
    fake_session = _FakeSession()

    async def _override() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, fake_session)

    app.dependency_overrides[get_db_session] = _override

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        missing = await client.get("/_test/me")
        assert missing.status_code == 401

        refresh_tok = create_refresh_token(
            user_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            role=OrganizationRole.OWNER,
            settings=test_settings,
        )
        wrong_type = await client.get(
            "/_test/me",
            headers={"Authorization": f"Bearer {refresh_tok}"},
        )
        assert wrong_type.status_code == 401


async def test_db_role_overrides_stale_jwt_role_and_sets_rls_guc(
    app: FastAPI,
    test_settings: Settings,
) -> None:
    _mount_rbac_test_routes(app)
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()

    # JWT claims ADMIN, but DB membership was downgraded to VIEWER.
    downgraded_membership = Membership(
        id=uuid.uuid4(),
        organization_id=org_id,
        user_id=user_id,
        role=OrganizationRole.VIEWER.value,
        is_active=True,
    )
    fake_session = _FakeSession(scalar_result=downgraded_membership)

    async def _override() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, fake_session)

    app.dependency_overrides[get_db_session] = _override

    stale_admin_token = create_access_token(
        user_id=user_id,
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
        settings=test_settings,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        me = await client.get(
            "/_test/me",
            headers={"Authorization": f"Bearer {stale_admin_token}"},
        )
        assert me.status_code == 200
        assert me.json()["role"] == OrganizationRole.VIEWER.value
        assert any(
            "set_config('app.current_organization_id'" in sql
            and params == {"org_id": str(org_id)}
            for sql, params in fake_session.executed
        )

        admin_attempt = await client.get(
            "/_test/admin-only",
            headers={"Authorization": f"Bearer {stale_admin_token}"},
        )
        assert admin_attempt.status_code == 403
        assert admin_attempt.json()["error_code"] == "forbidden"


async def test_require_roles_enforces_exact_role_membership(
    app: FastAPI,
    test_settings: Settings,
) -> None:
    _mount_rbac_test_routes(app)
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    admin_membership = Membership(
        id=uuid.uuid4(),
        organization_id=org_id,
        user_id=user_id,
        role=OrganizationRole.ADMIN.value,
        is_active=True,
    )
    fake_session = _FakeSession(scalar_result=admin_membership)

    async def _override() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, fake_session)

    app.dependency_overrides[get_db_session] = _override

    token = create_access_token(
        user_id=user_id,
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
        settings=test_settings,
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        denied = await client.get(
            "/_test/owner-only",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert denied.status_code == 403

        allowed = await client.get(
            "/_test/admin-only",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert allowed.status_code == 200


def test_tenant_scoped_repository_blocks_cross_tenant_writes() -> None:
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    ctx_a = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_a,
        role=OrganizationRole.ADMIN,
    )
    fake_session = _FakeSession()
    repo = MembershipRepository(cast(AsyncSession, fake_session), ctx_a)

    # Automatically assigns active tenant when organization_id is omitted.
    in_scope = Membership(user_id=uuid.uuid4(), role=OrganizationRole.MEMBER.value)
    repo.add(in_scope)
    assert in_scope.organization_id == org_a
    assert in_scope in fake_session.added

    # Rejects explicit cross-tenant write.
    cross_tenant = Membership(
        organization_id=org_b,
        user_id=uuid.uuid4(),
        role=OrganizationRole.MEMBER.value,
    )
    with pytest.raises(ForbiddenError):
        repo.add(cross_tenant)


def test_rls_ddl_helpers_generate_strict_policies_and_reject_bad_identifiers() -> None:
    enable_sql = enable_tenant_rls_statements("audit_logs")
    assert len(enable_sql) == 3
    assert "ENABLE ROW LEVEL SECURITY" in enable_sql[0]
    assert "FORCE ROW LEVEL SECURITY" in enable_sql[1]
    assert "organization_id = app_current_organization_id()" in enable_sql[2]

    disable_sql = disable_tenant_rls_statements("audit_logs")
    assert len(disable_sql) == 3
    assert "DROP POLICY IF EXISTS tenant_isolation_audit_logs ON audit_logs" in disable_sql[0]

    with pytest.raises(ValueError):
        enable_tenant_rls_statements("audit_logs; DROP TABLE users;--")
