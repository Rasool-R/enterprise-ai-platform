"""Database integration tests for document upload, deduplication, and tenant isolation."""

from typing import Any, cast

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.db


async def _register(client: AsyncClient, *, email: str, slug: str) -> dict[str, Any]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": "Uploader",
            "organization_name": slug,
            "organization_slug": slug,
        },
    )
    assert resp.status_code == 201
    return cast(dict[str, Any], resp.json())


async def test_document_upload_dedup_and_cross_tenant_isolation(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    org_a = await _register(db_client, email="up-a@doc.example", slug="doc-org-a")
    org_b = await _register(db_client, email="up-b@doc.example", slug="doc-org-b")

    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    sample_bytes = "سیاست داخلی شرکت الف - بند ۱".encode()

    first = await db_client.post(
        "/api/v1/documents",
        headers=headers_a,
        files={"file": ("policy_fa.txt", sample_bytes, "text/plain")},
    )
    assert first.status_code == 201
    doc_a = first.json()
    assert doc_a["document_type"] == "txt"
    assert doc_a["status"] == "uploaded"
    assert doc_a["current_stage"] == "upload"

    # Same content in same organization returns 409 duplicate_document.
    dup = await db_client.post(
        "/api/v1/documents",
        headers=headers_a,
        files={"file": ("policy_copy.txt", sample_bytes, "text/plain")},
    )
    assert dup.status_code == 409
    assert dup.json()["error_code"] == "duplicate_document"
    assert dup.json()["details"]["existing_document_id"] == doc_a["id"]

    # Same content in a different organization succeeds independently.
    other_org = await db_client.post(
        "/api/v1/documents",
        headers=headers_b,
        files={"file": ("policy_b.txt", sample_bytes, "text/plain")},
    )
    assert other_org.status_code == 201
    doc_b = other_org.json()
    assert doc_b["id"] != doc_a["id"]

    # Org A cannot fetch Org B's document by UUID.
    cross_get = await db_client.get(f"/api/v1/documents/{doc_b['id']}", headers=headers_a)
    assert cross_get.status_code == 404

    list_a = await db_client.get("/api/v1/documents", headers=headers_a)
    assert list_a.status_code == 200
    assert [d["id"] for d in list_a.json()] == [doc_a["id"]]

    # Verify PostgreSQL RLS is enabled and forced on documents table.
    async with db_session_factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT relrowsecurity, relforcerowsecurity "
                    "FROM pg_class WHERE relname = 'documents'"
                )
            )
        ).one()
        assert row[0] is True
        assert row[1] is True
