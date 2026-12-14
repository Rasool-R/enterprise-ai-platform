"""Database integration tests for user/organization erasure and data retention purges."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from app.conversations.models import Conversation
from app.db.tenant import apply_rls_tenant_context
from httpx import AsyncClient
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.db


async def _register(client: AsyncClient, *, email: str, slug: str) -> dict[str, Any]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": f"Owner {slug}",
            "organization_name": slug,
            "organization_slug": slug,
        },
    )
    assert resp.status_code == 201
    return cast(dict[str, Any], resp.json())


async def test_user_erasure_enforces_last_owner_guard_and_deletes_private_conversations(
    db_client: AsyncClient,
) -> None:
    org = await _register(db_client, email="priv-owner@example.com", slug="priv-user-org")
    owner_h = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    # Sole active owner cannot self-delete.
    sole_owner_del = await db_client.delete("/api/v1/users/me", headers=owner_h)
    assert sole_owner_del.status_code == 409

    # Add a member who creates a private conversation and then deletes their own account.
    add_member = await db_client.post(
        "/api/v1/organizations/current/members",
        headers=owner_h,
        json={
            "email": "priv-member@example.com",
            "full_name": "Member To Erase",
            "password": "StrongPassword123!",
            "role": "member",
        },
    )
    assert add_member.status_code == 201

    login = await db_client.post(
        "/api/v1/auth/login",
        json={
            "email": "priv-member@example.com",
            "password": "StrongPassword123!",
            "organization_slug": "priv-user-org",
        },
    )
    assert login.status_code == 200
    member_h = {"Authorization": f"Bearer {login.json()['tokens']['access_token']}"}

    conv = await db_client.post(
        "/api/v1/conversations",
        headers=member_h,
        json={"title": "Private member thread"},
    )
    assert conv.status_code == 201

    erased = await db_client.delete("/api/v1/users/me", headers=member_h)
    assert erased.status_code == 200
    assert erased.json()["deleted"] is True
    assert erased.json()["conversations_deleted"] == 1
    assert erased.json()["memberships_removed"] == 1

    # Deleted user's token is immediately rejected.
    me_after = await db_client.get("/api/v1/users/me", headers=member_h)
    assert me_after.status_code == 401

    # Content-free audit event recorded in organization.
    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=owner_h)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert "user.deleted" in actions
    assert "priv-member@example.com" not in str(audits.json())


async def test_organization_erasure_cascades_all_tenant_data_and_binaries(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    org = await _register(db_client, email="erase-org@example.com", slug="erase-me-org")
    org_id = uuid.UUID(org["organization"]["id"])
    owner_h = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    upload = await db_client.post(
        "/api/v1/documents",
        headers=owner_h,
        files={"file": ("secret.txt", b"Section 1: Confidential data.", "text/plain")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]
    assert (await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=owner_h)).status_code == 200

    conv = await db_client.post("/api/v1/conversations", headers=owner_h, json={})
    assert conv.status_code == 201

    # Wrong confirmation slug is rejected.
    bad_del = await db_client.request(
        "DELETE",
        "/api/v1/organizations/current",
        headers=owner_h,
        json={"confirm_slug": "wrong-slug"},
    )
    assert bad_del.status_code == 409

    erased = await db_client.request(
        "DELETE",
        "/api/v1/organizations/current",
        headers=owner_h,
        json={"confirm_slug": "erase-me-org"},
    )
    assert erased.status_code == 200
    body = erased.json()
    assert body["deleted"] is True
    assert body["documents_deleted"] == 1
    assert body["storage_files_deleted"] == 1
    assert body["chunks_deleted"] >= 1
    assert body["conversations_deleted"] == 1

    # Confirm zero leftover rows for the erased organization in PostgreSQL.
    async with db_session_factory() as session:
        await apply_rls_tenant_context(session, org_id)
        for table in ("documents", "document_chunks", "chunk_embeddings", "conversations"):
            remaining = await session.scalar(
                text(f"SELECT COUNT(*) FROM {table} WHERE organization_id = :oid"),  # noqa: S608
                {"oid": org_id},
            )
            assert remaining == 0


async def test_retention_purge_dry_run_and_execution(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    org = await _register(db_client, email="ret-owner@example.com", slug="ret-org")
    org_id = uuid.UUID(org["organization"]["id"])
    owner_h = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    old_conv = await db_client.post(
        "/api/v1/conversations",
        headers=owner_h,
        json={"title": "Aged conversation"},
    )
    fresh_conv = await db_client.post(
        "/api/v1/conversations",
        headers=owner_h,
        json={"title": "Recent conversation"},
    )
    assert old_conv.status_code == 201
    assert fresh_conv.status_code == 201
    old_conv_id = uuid.UUID(old_conv.json()["id"])

    # Age one conversation past the default 90-day retention window.
    async with db_session_factory() as session:
        await apply_rls_tenant_context(session, org_id)
        await session.execute(
            update(Conversation)
            .where(Conversation.id == old_conv_id)
            .values(updated_at=datetime.now(tz=UTC) - timedelta(days=120))
        )
        await session.commit()

    dry = await db_client.post(
        "/api/v1/organizations/current/retention/purge",
        headers=owner_h,
        json={"dry_run": True},
    )
    assert dry.status_code == 200
    assert dry.json()["dry_run"] is True
    assert dry.json()["conversations_purged"] == 1

    # Dry-run leaves the aged conversation intact.
    assert (await db_client.get(f"/api/v1/conversations/{old_conv_id}", headers=owner_h)).status_code == 200

    # Actual purge deletes only the aged conversation and keeps the recent one.
    executed = await db_client.post(
        "/api/v1/organizations/current/retention/purge",
        headers=owner_h,
        json={"dry_run": False},
    )
    assert executed.status_code == 200
    assert executed.json()["conversations_purged"] == 1

    assert (await db_client.get(f"/api/v1/conversations/{old_conv_id}", headers=owner_h)).status_code == 404
    assert (
        await db_client.get(f"/api/v1/conversations/{fresh_conv.json()['id']}", headers=owner_h)
    ).status_code == 200
