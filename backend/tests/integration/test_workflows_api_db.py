"""Database integration tests for LangGraph workflows, HITL approvals, RBAC, and RLS."""

import hashlib
import json
import math
import re
from collections import deque
from collections.abc import Sequence
from typing import Any, cast

import pytest
from app.llm.chat import ChatMessage
from app.llm.embeddings import EmbeddingBatchResult
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.conftest import FakeLLMProvider

pytestmark = pytest.mark.db

_TOKEN_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)


class _LexicalEmbeddingProvider:
    def __init__(self, *, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return "wf-lexical-embed"

    @property
    def model_version(self) -> str:
        return "v1"

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        vectors: list[tuple[float, ...]] = []
        total_tokens = 0
        for item in texts:
            buckets = [0.0] * self._dimension
            tokens = _TOKEN_RE.findall(item.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self._dimension
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                buckets[idx] += sign
            norm = math.sqrt(sum(v * v for v in buckets)) or 1.0
            vectors.append(tuple(round(v / norm, 6) for v in buckets))
            total_tokens += max(1, len(tokens))
        return EmbeddingBatchResult(
            vectors=tuple(vectors),
            model_name=self.model_name,
            model_version=self.model_version,
            dimension=self._dimension,
            prompt_tokens=total_tokens,
            estimated_cost_usd=round((total_tokens / 1_000_000.0) * 0.02, 8),
        )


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


async def _add_and_login(
    client: AsyncClient,
    *,
    owner_token: str,
    email: str,
    role: str,
    slug: str,
) -> dict[str, str]:
    add_resp = await client.post(
        "/api/v1/organizations/current/members",
        headers={"Authorization": f"Bearer {owner_token}"},
        json={
            "email": email,
            "full_name": f"{role} user",
            "password": "StrongPassword123!",
            "role": role,
        },
    )
    assert add_resp.status_code == 201

    login_resp = await client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "organization_slug": slug,
        },
    )
    assert login_resp.status_code == 200
    token = str(login_resp.json()["tokens"]["access_token"])
    return {"Authorization": f"Bearer {token}"}


async def test_workflow_hitl_pause_approve_resume_isolation_and_rls(
    db_client: AsyncClient,
    db_app: FastAPI,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_llm_provider: FakeLLMProvider,
) -> None:
    db_app.state.embedding_provider = _LexicalEmbeddingProvider(dimension=64)

    org_a = await _register(db_client, email="wf-a@example.com", slug="wf-org-a")
    org_b = await _register(db_client, email="wf-b@example.com", slug="wf-org-b")
    owner_a_token = str(org_a["tokens"]["access_token"])
    owner_a_h = {"Authorization": f"Bearer {owner_a_token}"}
    owner_b_h = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    member_a_h = await _add_and_login(
        db_client,
        owner_token=owner_a_token,
        email="member-wf@example.com",
        role="member",
        slug="wf-org-a",
    )
    approver_a_h = await _add_and_login(
        db_client,
        owner_token=owner_a_token,
        email="approver-wf@example.com",
        role="approver",
        slug="wf-org-a",
    )

    # Upload and ingest a contract document inside Org A.
    doc_resp = await db_client.post(
        "/api/v1/documents",
        headers=owner_a_h,
        files={
            "file": (
                "vendor_contract.txt",
                b"Section 1: Expiry\n\nVendor support contract expires on 2027-01-15.",
                "text/plain",
            )
        },
    )
    assert doc_resp.status_code == 201
    doc_id = str(doc_resp.json()["id"])
    assert (
        await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=owner_a_h)
    ).status_code == 200

    planner_script: deque[str] = deque(
        [
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_knowledge_base",
                    "arguments": {
                        "query": "Vendor support contract expires",
                        "top_k": 3,
                        "min_score": 0.1,
                    },
                    "rationale": "Locate vendor contract expiry date.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "create_compliance_ticket",
                    "arguments": {
                        "title": "Renew vendor support contract",
                        "summary": "Contract expires on 2027-01-15 and requires renewal.",
                        "priority": "high",
                        "related_document_ids": [doc_id],
                    },
                    "rationale": "Create renewal compliance ticket based on retrieved contract.",
                }
            ),
            json.dumps(
                {
                    "action": "finish",
                    "final_answer": (
                        "Renewal compliance ticket created after human approval "
                        "for the contract expiring on 2027-01-15."
                    ),
                    "rationale": "Approved ticket has been created.",
                }
            ),
        ]
    )

    def _responder(messages: Sequence[ChatMessage]) -> str:
        if "enterprise knowledge assistant" in messages[0].content:
            return "The vendor support contract expires on 2027-01-15 [1]."
        return planner_script.popleft()

    fake_llm_provider.responder = _responder

    # Step 1: Member starts workflow; RAG runs automatically, ticket pauses for HITL approval.
    start_resp = await db_client.post(
        "/api/v1/workflows/runs",
        headers=member_a_h,
        json={
            "goal": "Check when the vendor contract expires and open a renewal ticket.",
            "max_steps": 5,
        },
    )
    assert start_resp.status_code == 201
    run_body = start_resp.json()
    run_id = run_body["id"]
    assert run_body["status"] == "awaiting_approval"
    assert run_body["current_step"] == 2
    assert len(run_body["steps"]) == 2
    assert run_body["steps"][0]["tool_name"] == "search_knowledge_base"
    assert run_body["steps"][0]["status"] == "completed"
    assert run_body["steps"][1]["tool_name"] == "create_compliance_ticket"
    assert run_body["steps"][1]["status"] == "awaiting_approval"
    assert run_body["pending_approval"] is not None
    approval_id = run_body["pending_approval"]["id"]
    assert run_body["pending_approval"]["status"] == "pending"

    # Member cannot self-approve; Org B cannot access or approve Org A's workflow/approval.
    assert (
        await db_client.post(f"/api/v1/approvals/{approval_id}/approve", headers=member_a_h)
    ).status_code == 403
    assert (
        await db_client.get(f"/api/v1/workflows/runs/{run_id}", headers=owner_b_h)
    ).status_code == 404
    assert (
        await db_client.post(f"/api/v1/approvals/{approval_id}/approve", headers=owner_b_h)
    ).status_code == 404

    # Approver lists pending approvals and approves the tool call -> workflow resumes & completes.
    pending_list = await db_client.get("/api/v1/approvals?status=pending", headers=approver_a_h)
    assert pending_list.status_code == 200
    assert [item["id"] for item in pending_list.json()] == [approval_id]

    decision_resp = await db_client.post(
        f"/api/v1/approvals/{approval_id}/approve",
        headers=approver_a_h,
        json={"comment": "Verified expiry date; approved for ticket creation."},
    )
    assert decision_resp.status_code == 200
    decision_body = decision_resp.json()
    assert decision_body["approval"]["status"] == "approved"
    assert decision_body["approval"]["execution_result"]["status"] == "created"
    assert decision_body["approval"]["execution_result"]["ticket_id"].startswith("TKT-")
    assert decision_body["workflow_run"]["status"] == "completed"
    assert decision_body["workflow_run"]["pending_approval"] is None
    assert "2027-01-15" in decision_body["workflow_run"]["final_answer"]

    # Double-approval is rejected with 409 Conflict.
    dup_decision = await db_client.post(
        f"/api/v1/approvals/{approval_id}/approve",
        headers=approver_a_h,
    )
    assert dup_decision.status_code == 409

    # Verify PostgreSQL RLS is enabled and forced on workflow_runs and approval_requests.
    async with db_session_factory() as session:
        for table_name in ("workflow_runs", "approval_requests"):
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

    # Verify audit trail records workflow, approval, and tool side-effect events.
    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=owner_a_h)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert {
        "workflow.started",
        "workflow.awaiting_approval",
        "approval.approved",
        "tool.compliance_ticket_created",
        "workflow.completed",
    }.issubset(actions)


async def test_workflow_hitl_rejection_halts_run_without_executing_side_effect(
    db_client: AsyncClient,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org = await _register(db_client, email="rej-owner@example.com", slug="rej-org")
    owner_h = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    fake_llm_provider.response_text = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "send_external_notification",
            "arguments": {
                "recipient_email": "partner@external.example",
                "subject": "Draft notice",
                "message": "Please confirm contract terms.",
            },
            "rationale": "Notify external vendor.",
        }
    )

    start_resp = await db_client.post(
        "/api/v1/workflows/runs",
        headers=owner_h,
        json={"goal": "Email external partner about contract terms."},
    )
    assert start_resp.status_code == 201
    approval_id = start_resp.json()["pending_approval"]["id"]

    reject_resp = await db_client.post(
        f"/api/v1/approvals/{approval_id}/reject",
        headers=owner_h,
        json={"comment": "Do not contact vendor before legal review."},
    )
    assert reject_resp.status_code == 200
    body = reject_resp.json()
    assert body["approval"]["status"] == "rejected"
    assert body["approval"]["execution_result"] is None
    assert body["workflow_run"]["status"] == "rejected"
    assert "Do not contact vendor" in body["workflow_run"]["final_answer"]

    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=owner_h)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert "approval.rejected" in actions
    assert "tool.external_notification_queued" not in actions
