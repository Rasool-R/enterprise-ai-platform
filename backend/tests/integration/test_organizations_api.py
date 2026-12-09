"""Database integration tests for organization, membership, and RLS-backed audit endpoints."""

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.db


async def test_organization_members_and_audit_log_lifecycle(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    reg = await db_client.post(
        "/api/v1/auth/register",
        json={
            "email": "owner@orglife.example",
            "password": "StrongPassword123!",
            "full_name": "Org Owner",
            "organization_name": "Original Org",
            "organization_slug": "original-org",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["tokens"]["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    me = await db_client.get("/api/v1/users/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "owner@orglife.example"
    assert me.json()["role"] == "owner"

    renamed = await db_client.patch(
        "/api/v1/organizations/current",
        headers=headers,
        json={"name": "Renamed Org"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Renamed Org"

    added = await db_client.post(
        "/api/v1/organizations/current/members",
        headers=headers,
        json={
            "email": "analyst@orglife.example",
            "full_name": "Data Analyst",
            "password": "StrongPassword123!",
            "role": "member",
        },
    )
    assert added.status_code == 201
    membership_id = added.json()["membership_id"]
    assert added.json()["role"] == "member"

    promoted = await db_client.patch(
        f"/api/v1/organizations/current/members/{membership_id}",
        headers=headers,
        json={"role": "approver"},
    )
    assert promoted.status_code == 200
    assert promoted.json()["role"] == "approver"

    members = await db_client.get("/api/v1/organizations/current/members", headers=headers)
    assert members.status_code == 200
    assert len(members.json()) == 2

    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert {"organization.updated", "membership.created", "membership.updated"}.issubset(actions)

    # Confirm PostgreSQL RLS is enabled and forced on audit_logs.
    async with db_session_factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT relrowsecurity, relforcerowsecurity "
                    "FROM pg_class WHERE relname = 'audit_logs'"
                )
            )
        ).one()
        assert row[0] is True
        assert row[1] is True
