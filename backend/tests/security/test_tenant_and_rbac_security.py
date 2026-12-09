"""Database-backed security tests for tenant isolation, RLS, and privilege escalation."""

import uuid
from typing import Any, cast

import pytest
from app.auth.roles import OrganizationRole
from app.auth.security import create_access_token
from app.core.config import Settings
from app.db.tenant import apply_rls_tenant_context
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.db


async def _register_org(
    client: AsyncClient,
    *,
    email: str,
    slug: str,
    org_name: str,
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": f"Owner {org_name}",
            "organization_name": org_name,
            "organization_slug": slug,
        },
    )
    assert response.status_code == 201
    return cast(dict[str, Any], response.json())


async def _add_member_and_login(
    client: AsyncClient,
    *,
    owner_token: str,
    email: str,
    role: OrganizationRole,
    org_slug: str,
) -> tuple[str, str, str]:
    add_resp = await client.post(
        "/api/v1/organizations/current/members",
        headers={"Authorization": f"Bearer {owner_token}"},
        json={
            "email": email,
            "full_name": f"{role.value.title()} User",
            "password": "StrongPassword123!",
            "role": role.value,
        },
    )
    assert add_resp.status_code == 201
    membership_id = str(add_resp.json()["membership_id"])

    login_resp = await client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "organization_slug": org_slug,
        },
    )
    assert login_resp.status_code == 200
    tokens = login_resp.json()["tokens"]
    return membership_id, str(tokens["access_token"]), str(tokens["refresh_token"])


async def test_cross_tenant_isolation_and_forged_org_claim_rejection(
    db_client: AsyncClient,
    db_app: FastAPI,
) -> None:
    org_a = await _register_org(
        db_client,
        email="owner-a@alpha.example",
        slug="sec-alpha",
        org_name="Alpha Corp",
    )
    org_b = await _register_org(
        db_client,
        email="owner-b@beta.example",
        slug="sec-beta",
        org_name="Beta Corp",
    )

    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    # Generate organization audit events and members in both tenants.
    assert (
        await db_client.patch(
            "/api/v1/organizations/current",
            headers=headers_a,
            json={"name": "Alpha Corp Updated"},
        )
    ).status_code == 200
    assert (
        await db_client.patch(
            "/api/v1/organizations/current",
            headers=headers_b,
            json={"name": "Beta Corp Updated"},
        )
    ).status_code == 200

    beta_member_id, _, _ = await _add_member_and_login(
        db_client,
        owner_token=org_b["tokens"]["access_token"],
        email="member-b@beta.example",
        role=OrganizationRole.MEMBER,
        org_slug="sec-beta",
    )

    # Tenant A sees only its own organization, members, and audit logs.
    cur_a = await db_client.get("/api/v1/organizations/current", headers=headers_a)
    assert cur_a.status_code == 200
    assert cur_a.json()["id"] == org_a["organization"]["id"]

    members_a = await db_client.get("/api/v1/organizations/current/members", headers=headers_a)
    assert members_a.status_code == 200
    assert all(m["email"].endswith("@alpha.example") for m in members_a.json())

    audits_a = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers_a)
    assert audits_a.status_code == 200
    assert len(audits_a.json()) >= 1
    assert all(entry["organization_id"] == org_a["organization"]["id"] for entry in audits_a.json())

    # Tenant A cannot mutate Tenant B's membership by UUID.
    cross_patch = await db_client.patch(
        f"/api/v1/organizations/current/members/{beta_member_id}",
        headers=headers_a,
        json={"role": "admin"},
    )
    assert cross_patch.status_code == 404

    # Even a token signed with server secret pairing User A with Org B is rejected.
    settings: Settings = db_app.state.settings
    forged_cross_tenant_token = create_access_token(
        user_id=uuid.UUID(org_a["user"]["id"]),
        organization_id=uuid.UUID(org_b["organization"]["id"]),
        role=OrganizationRole.OWNER,
        settings=settings,
    )
    forged_resp = await db_client.get(
        "/api/v1/organizations/current/audit-logs",
        headers={"Authorization": f"Bearer {forged_cross_tenant_token}"},
    )
    assert forged_resp.status_code == 401


async def test_postgresql_rls_enforces_audit_log_isolation_at_database_layer(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    org_a = await _register_org(
        db_client,
        email="rls-a@alpha.example",
        slug="rls-alpha",
        org_name="RLS Alpha",
    )
    org_b = await _register_org(
        db_client,
        email="rls-b@beta.example",
        slug="rls-beta",
        org_name="RLS Beta",
    )

    assert (
        await db_client.patch(
            "/api/v1/organizations/current",
            headers={"Authorization": f"Bearer {org_a['tokens']['access_token']}"},
            json={"name": "RLS Alpha Renamed"},
        )
    ).status_code == 200
    assert (
        await db_client.patch(
            "/api/v1/organizations/current",
            headers={"Authorization": f"Bearer {org_b['tokens']['access_token']}"},
            json={"name": "RLS Beta Renamed"},
        )
    ).status_code == 200

    org_a_id = uuid.UUID(org_a["organization"]["id"])
    org_b_id = uuid.UUID(org_b["organization"]["id"])

    async with db_session_factory() as session:
        # Use a non-superuser role inside the rolled-back transaction so RLS is enforced.
        await session.execute(text("CREATE ROLE rls_probe_role NOLOGIN NOSUPERUSER NOBYPASSRLS"))
        await session.execute(text("GRANT SELECT ON audit_logs TO rls_probe_role"))
        await session.execute(text("SET LOCAL ROLE rls_probe_role"))
        try:
            await session.execute(
                text("SELECT set_config('app.current_organization_id', '', true)")
            )
            unset_count = await session.scalar(text("SELECT COUNT(*) FROM audit_logs"))
            assert unset_count == 0

            await apply_rls_tenant_context(session, org_a_id)
            rows_a = (
                (await session.execute(text("SELECT DISTINCT organization_id FROM audit_logs")))
                .scalars()
                .all()
            )
            assert [uuid.UUID(str(val)) for val in rows_a] == [org_a_id]

            await apply_rls_tenant_context(session, org_b_id)
            rows_b = (
                (await session.execute(text("SELECT DISTINCT organization_id FROM audit_logs")))
                .scalars()
                .all()
            )
            assert [uuid.UUID(str(val)) for val in rows_b] == [org_b_id]
        finally:
            await session.execute(text("RESET ROLE"))


async def test_rbac_blocks_privilege_escalation_across_roles(db_client: AsyncClient) -> None:
    org = await _register_org(
        db_client,
        email="owner@rbac.example",
        slug="rbac-sec",
        org_name="RBAC Corp",
    )
    owner_token = str(org["tokens"]["access_token"])
    owner_headers = {"Authorization": f"Bearer {owner_token}"}

    owner_members = (
        await db_client.get("/api/v1/organizations/current/members", headers=owner_headers)
    ).json()
    owner_membership_id = str(owner_members[0]["membership_id"])

    viewer_id, viewer_tok, _ = await _add_member_and_login(
        db_client,
        owner_token=owner_token,
        email="viewer@rbac.example",
        role=OrganizationRole.VIEWER,
        org_slug="rbac-sec",
    )
    _, member_tok, _ = await _add_member_and_login(
        db_client,
        owner_token=owner_token,
        email="member@rbac.example",
        role=OrganizationRole.MEMBER,
        org_slug="rbac-sec",
    )
    _, approver_tok, _ = await _add_member_and_login(
        db_client,
        owner_token=owner_token,
        email="approver@rbac.example",
        role=OrganizationRole.APPROVER,
        org_slug="rbac-sec",
    )
    _, admin_tok, _ = await _add_member_and_login(
        db_client,
        owner_token=owner_token,
        email="admin@rbac.example",
        role=OrganizationRole.ADMIN,
        org_slug="rbac-sec",
    )

    viewer_h = {"Authorization": f"Bearer {viewer_tok}"}
    member_h = {"Authorization": f"Bearer {member_tok}"}
    approver_h = {"Authorization": f"Bearer {approver_tok}"}
    admin_h = {"Authorization": f"Bearer {admin_tok}"}

    # Viewer restrictions
    assert (
        await db_client.get("/api/v1/organizations/current", headers=viewer_h)
    ).status_code == 200
    assert (
        await db_client.patch(
            "/api/v1/organizations/current",
            headers=viewer_h,
            json={"name": "Hijacked"},
        )
    ).status_code == 403
    assert (
        await db_client.get("/api/v1/organizations/current/members", headers=viewer_h)
    ).status_code == 403
    assert (
        await db_client.get("/api/v1/organizations/current/audit-logs", headers=viewer_h)
    ).status_code == 403

    # Member & Approver restrictions
    for headers in (member_h, approver_h):
        assert (
            await db_client.get("/api/v1/organizations/current/members", headers=headers)
        ).status_code == 200
        assert (
            await db_client.patch(
                "/api/v1/organizations/current",
                headers=headers,
                json={"name": "Unauthorized"},
            )
        ).status_code == 403
        assert (
            await db_client.post(
                "/api/v1/organizations/current/members",
                headers=headers,
                json={
                    "email": "rogue@rbac.example",
                    "full_name": "Rogue",
                    "password": "StrongPassword123!",
                    "role": "admin",
                },
            )
        ).status_code == 403
        assert (
            await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers)
        ).status_code == 403

    # Admin cannot escalate to or modify owner, but can manage non-owner members.
    assert (
        await db_client.get("/api/v1/organizations/current/audit-logs", headers=admin_h)
    ).status_code == 200
    assert (
        await db_client.post(
            "/api/v1/organizations/current/members",
            headers=admin_h,
            json={
                "email": "shadow-owner@rbac.example",
                "full_name": "Shadow Owner",
                "password": "StrongPassword123!",
                "role": "owner",
            },
        )
    ).status_code == 403
    assert (
        await db_client.patch(
            f"/api/v1/organizations/current/members/{owner_membership_id}",
            headers=admin_h,
            json={"role": "viewer"},
        )
    ).status_code == 403
    assert (
        await db_client.patch(
            f"/api/v1/organizations/current/members/{viewer_id}",
            headers=admin_h,
            json={"role": "owner"},
        )
    ).status_code == 403
    assert (
        await db_client.patch(
            f"/api/v1/organizations/current/members/{viewer_id}",
            headers=admin_h,
            json={"role": "member"},
        )
    ).status_code == 200


async def test_role_downgrade_and_deactivation_revoke_access_immediately(
    db_client: AsyncClient,
) -> None:
    org = await _register_org(
        db_client,
        email="owner@revoke.example",
        slug="revoke-sec",
        org_name="Revoke Corp",
    )
    owner_token = str(org["tokens"]["access_token"])
    owner_headers = {"Authorization": f"Bearer {owner_token}"}

    admin_id, admin_access, admin_refresh = await _add_member_and_login(
        db_client,
        owner_token=owner_token,
        email="admin@revoke.example",
        role=OrganizationRole.ADMIN,
        org_slug="revoke-sec",
    )
    admin_headers = {"Authorization": f"Bearer {admin_access}"}

    assert (
        await db_client.get("/api/v1/organizations/current/audit-logs", headers=admin_headers)
    ).status_code == 200

    # Owner downgrades admin to viewer; existing JWT immediately loses admin permissions.
    assert (
        await db_client.patch(
            f"/api/v1/organizations/current/members/{admin_id}",
            headers=owner_headers,
            json={"role": "viewer"},
        )
    ).status_code == 200

    assert (
        await db_client.get("/api/v1/organizations/current/audit-logs", headers=admin_headers)
    ).status_code == 403
    me_after_downgrade = await db_client.get("/api/v1/users/me", headers=admin_headers)
    assert me_after_downgrade.status_code == 200
    assert me_after_downgrade.json()["role"] == "viewer"

    # Owner deactivates membership; both access and refresh tokens stop working immediately.
    assert (
        await db_client.patch(
            f"/api/v1/organizations/current/members/{admin_id}",
            headers=owner_headers,
            json={"is_active": False},
        )
    ).status_code == 200

    assert (await db_client.get("/api/v1/users/me", headers=admin_headers)).status_code == 401
    assert (
        await db_client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": admin_refresh},
        )
    ).status_code == 401
