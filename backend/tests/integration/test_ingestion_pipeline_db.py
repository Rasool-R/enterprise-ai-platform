"""Database integration tests for ingestion, pgvector storage, re-embedding, and deletion."""

import uuid
from typing import Any, cast

import pymupdf
import pytest
from app.auth.roles import OrganizationRole
from app.db.tenant import TenantContext, apply_rls_tenant_context
from app.ingestion.models import ChunkEmbedding, DocumentChunk
from app.ingestion.pipeline import IngestionPipeline
from app.storage.base import StorageBackend
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.conftest import FakeEmbeddingProvider

pytestmark = pytest.mark.db


def _build_sample_pdf() -> bytes:
    doc = pymupdf.open()
    try:
        p1 = doc.new_page()
        p1.insert_text(
            (72, 72),
            "Section 1: Leave Policy\n\nFull-time employees receive 20 days of annual leave.",
        )
        p2 = doc.new_page()
        p2.insert_text(
            (72, 72),
            "Section 2: Contract Renewal\n\nVendor agreement expires on 2027-01-15.",
        )
        return bytes(doc.tobytes())
    finally:
        doc.close()


async def _register(client: AsyncClient, *, email: str, slug: str) -> dict[str, Any]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": "Ingestion Owner",
            "organization_name": slug,
            "organization_slug": slug,
        },
    )
    assert resp.status_code == 201
    return cast(dict[str, Any], resp.json())


async def test_ingest_reembed_cross_tenant_and_complete_deletion(
    db_client: AsyncClient,
    db_app: FastAPI,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    org_a = await _register(db_client, email="ing-a@pipe.example", slug="pipe-org-a")
    org_b = await _register(db_client, email="ing-b@pipe.example", slug="pipe-org-b")

    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    # Upload and ingest a PDF document in Org A.
    upload_pdf = await db_client.post(
        "/api/v1/documents",
        headers=headers_a,
        files={"file": ("policy.pdf", _build_sample_pdf(), "application/pdf")},
    )
    assert upload_pdf.status_code == 201
    doc_id = uuid.UUID(upload_pdf.json()["id"])

    ingested = await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers_a)
    assert ingested.status_code == 200
    body = ingested.json()
    assert body["status"] == "ready"
    assert body["current_stage"] == "completed"
    assert body["doc_metadata"]["chunk_count"] >= 2
    assert body["doc_metadata"]["active_embedding"]["model"] == "test-multilingual-embed"
    assert body["doc_metadata"]["active_embedding"]["dimension"] == 8

    # Idempotent re-ingest produces the same chunk count without errors.
    reingested = await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers_a)
    assert reingested.status_code == 200
    assert reingested.json()["doc_metadata"]["chunk_count"] == body["doc_metadata"]["chunk_count"]

    chunks_resp = await db_client.get(f"/api/v1/documents/{doc_id}/chunks", headers=headers_a)
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()
    assert len(chunks) == body["doc_metadata"]["chunk_count"]
    assert {c["page_number"] for c in chunks} == {1, 2}

    # Cross-tenant isolation: Org B cannot ingest, inspect chunks, or delete Org A's document.
    assert (
        await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers_b)
    ).status_code == 404
    assert (
        await db_client.get(f"/api/v1/documents/{doc_id}/chunks", headers=headers_b)
    ).status_code == 404
    assert (
        await db_client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b)
    ).status_code == 404

    # Zero-downtime re-embedding cutover to a new model and vector dimension.
    org_a_id = uuid.UUID(org_a["organization"]["id"])
    user_a_id = uuid.UUID(org_a["user"]["id"])
    storage: StorageBackend = db_app.state.storage_backend
    new_provider = FakeEmbeddingProvider(model_name="bge-m3", model_version="v2", dimension=16)

    async with db_session_factory() as session:
        await apply_rls_tenant_context(session, org_a_id)
        tenant_a = TenantContext(
            user_id=user_a_id,
            organization_id=org_a_id,
            role=OrganizationRole.OWNER,
        )
        pipeline = IngestionPipeline(
            session=session,
            tenant=tenant_a,
            storage=storage,
            embedding_provider=new_provider,
        )
        updated_doc = await pipeline.reembed_document(doc_id, target_provider=new_provider)
        assert updated_doc.doc_metadata["active_embedding"] == {
            "model": "bge-m3",
            "version": "v2",
            "dimension": 16,
        }

        all_embs = list(
            (
                await session.scalars(
                    select(ChunkEmbedding).where(ChunkEmbedding.document_id == doc_id)
                )
            ).all()
        )
        active_embs = [e for e in all_embs if e.is_active]
        inactive_embs = [e for e in all_embs if not e.is_active]
        assert len(active_embs) == len(chunks)
        assert len(inactive_embs) == len(chunks)
        assert all(e.embedding_model == "bge-m3" and e.embedding_dim == 16 for e in active_embs)
        assert all(e.embedding_model == "test-multilingual-embed" for e in inactive_embs)

        # Verify PostgreSQL RLS is enabled and forced on both tables.
        for table_name in ("document_chunks", "chunk_embeddings"):
            row = (
                await session.execute(
                    text(
                        "SELECT relrowsecurity, relforcerowsecurity "
                        "FROM pg_class WHERE relname = :tbl"
                    ),
                    {"tbl": table_name},
                )
            ).one()
            assert row[0] is True
            assert row[1] is True

    # Complete deletion removes document, chunks, embeddings, binary file, and logs audit event.
    deleted = await db_client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert deleted.status_code == 200
    del_body = deleted.json()
    assert del_body["deleted"] is True
    assert del_body["chunks_deleted"] == len(chunks)
    assert del_body["storage_deleted"] is True

    assert (
        await db_client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
    ).status_code == 404

    async with db_session_factory() as session:
        await apply_rls_tenant_context(session, org_a_id)
        rem_chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_id == doc_id)
                )
            ).all()
        )
        rem_embs = list(
            (
                await session.scalars(
                    select(ChunkEmbedding).where(ChunkEmbedding.document_id == doc_id)
                )
            ).all()
        )
        assert rem_chunks == []
        assert rem_embs == []

    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers_a)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert {
        "document.uploaded",
        "document.ingested",
        "document.reembedded",
        "document.deleted",
    }.issubset(actions)
