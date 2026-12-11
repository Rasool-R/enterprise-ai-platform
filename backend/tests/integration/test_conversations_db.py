"""Database integration tests for multi-turn conversations, follow-up rewrite, and RLS."""

from collections.abc import Sequence
from typing import Any, cast

import pytest
from app.llm.chat import ChatMessage
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.conftest import FakeLLMProvider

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


async def test_multiturn_conversation_followup_rewrite_summary_isolation_and_rls(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org_a = await _register(db_client, email="conv-owner@example.com", slug="conv-org-a")
    org_b = await _register(db_client, email="conv-other-org@example.com", slug="conv-org-b")
    owner_a_token = str(org_a["tokens"]["access_token"])
    headers_a = {"Authorization": f"Bearer {owner_a_token}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    # Add a second user inside the SAME organization to verify per-user conversation privacy.
    add_member = await db_client.post(
        "/api/v1/organizations/current/members",
        headers=headers_a,
        json={
            "email": "conv-member@example.com",
            "full_name": "Org A Member",
            "password": "StrongPassword123!",
            "role": "member",
        },
    )
    assert add_member.status_code == 201
    member_login = await db_client.post(
        "/api/v1/auth/login",
        json={
            "email": "conv-member@example.com",
            "password": "StrongPassword123!",
            "organization_slug": "conv-org-a",
        },
    )
    assert member_login.status_code == 200
    member_headers = {"Authorization": f"Bearer {member_login.json()['tokens']['access_token']}"}

    # Upload and ingest a bilingual contract document.
    upload = await db_client.post(
        "/api/v1/documents",
        headers=headers_a,
        files={
            "file": (
                "alpha_contract.txt",
                (
                    b"Section 1: Term\n\n"
                    b"The Alpha Cloud support contract expires on 2027-01-15.\n\n"
                    b"Section 2: Renewal Notice\n\n"
                    b"Renewal of the Alpha Cloud contract requires 30 days written notice."
                ),
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]
    assert (
        await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers_a)
    ).status_code == 200

    rewrite_calls = 0

    def _responder(messages: Sequence[ChatMessage]) -> str:
        nonlocal rewrite_calls
        system_prompt = messages[0].content
        if "rewrite follow-up user questions" in system_prompt.lower():
            rewrite_calls += 1
            return "Alpha Cloud contract renewal written notice days"
        if "notice" in messages[-1].content.lower():
            return "Alpha Cloud contract renewal requires 30 days written notice [1]."
        return "The Alpha Cloud support contract expires on 2027-01-15 [1]."

    fake_llm_provider.responder = _responder

    # Create conversation.
    created = await db_client.post("/api/v1/conversations", headers=headers_a, json={})
    assert created.status_code == 201
    conv_id = created.json()["id"]

    # Turn 1: no prior history -> zero follow-up rewrite LLM calls.
    turn_1 = await db_client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers_a,
        json={
            "query": "When does the Alpha Cloud support contract expire?",
            "retrieval_mode": "keyword",
        },
    )
    assert turn_1.status_code == 200
    body_1 = turn_1.json()
    assert body_1["grounded"] is True
    assert body_1["conversation_id"] == conv_id
    assert body_1["rewritten_query"] is None
    assert body_1["prompt_id"] == "rag_grounded_qa"
    assert body_1["prompt_version"] == "1.0.0"
    assert rewrite_calls == 0

    # Turn 2: ambiguous follow-up relies on rewrite to retrieve renewal notice chunk.
    turn_2 = await db_client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers_a,
        json={"query": "How much advance notice does it need?", "retrieval_mode": "keyword"},
    )
    assert turn_2.status_code == 200
    body_2 = turn_2.json()
    assert body_2["grounded"] is True
    assert body_2["rewritten_query"] == "Alpha Cloud contract renewal written notice days"
    assert "30 days" in body_2["answer"]
    assert rewrite_calls == 1

    # Send 2 more turns (total 8 messages > default window of 6) to trigger rolling summary.
    for idx in range(2):
        extra = await db_client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers_a,
            json={
                "query": f"Confirm Alpha Cloud notice requirement #{idx + 1}",
                "retrieval_mode": "keyword",
            },
        )
        assert extra.status_code == 200

    detail = await db_client.get(f"/api/v1/conversations/{conv_id}", headers=headers_a)
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["title"].startswith("When does the Alpha Cloud")
    assert len(detail_body["messages"]) == 8
    assert detail_body["summarized_message_count"] == 2
    assert detail_body["summary"] is not None
    assert "Alpha Cloud" in detail_body["summary"]
    assert detail_body["total_tokens_used"] > 0

    # Privacy & cross-tenant isolation: same-org member and other-org owner both get 404.
    assert (
        await db_client.get(f"/api/v1/conversations/{conv_id}", headers=member_headers)
    ).status_code == 404
    assert (
        await db_client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=member_headers,
            json={"query": "Unauthorized read"},
        )
    ).status_code == 404
    assert (
        await db_client.get(f"/api/v1/conversations/{conv_id}", headers=headers_b)
    ).status_code == 404

    # Verify PostgreSQL RLS is enabled and forced on both conversation tables.
    async with db_session_factory() as session:
        for tbl in ("conversations", "conversation_messages"):
            row = (
                await session.execute(
                    text(
                        "SELECT relrowsecurity, relforcerowsecurity "
                        "FROM pg_class WHERE relname = :tbl"
                    ),
                    {"tbl": tbl},
                )
            ).one()
            assert row[0] is True
            assert row[1] is True

    # Delete conversation and verify content-free audit log.
    deleted = await db_client.delete(f"/api/v1/conversations/{conv_id}", headers=headers_a)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["messages_deleted"] == 8
    assert (
        await db_client.get(f"/api/v1/conversations/{conv_id}", headers=headers_a)
    ).status_code == 404

    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers_a)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert {"conversation.created", "rag.query_executed", "conversation.deleted"}.issubset(actions)
    assert "advance notice" not in str(audits.json())
