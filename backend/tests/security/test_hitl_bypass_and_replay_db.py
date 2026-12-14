"""Security and DB integration tests for HITL payload hashing, expiry, cancel, and replay."""

import json
import uuid
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from app.db.tenant import apply_rls_tenant_context
from app.llm.chat import ChatMessage
from app.workflows.models import ApprovalRequest
from httpx import AsyncClient
from sqlalchemy import text, update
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
        json={"email": email, "password": "StrongPassword123!", "organization_slug": slug},
    )
    assert login_resp.status_code == 200
    return {"Authorization": f"Bearer {login_resp.json()['tokens']['access_token']}"}


async def test_tampered_payload_invalidates_approval_and_blocks_side_effect(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org = await _register(db_client, email="tamper@example.com", slug="tamper-org")
    org_id = uuid.UUID(org["organization"]["id"])
    headers = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    fake_llm_provider.response_text = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "send_external_notification",
            "arguments": {
                "recipient_email": "owner@acme.example",
                "subject": "Renewal Notice",
                "message": "Contract expires next month.",
            },
            "rationale": "Notify contract owner.",
        }
    )

    run_resp = await db_client.post(
        "/api/v1/workflows/runs",
        headers=headers,
        json={"goal": "Notify contract owner about renewal."},
    )
    assert run_resp.status_code == 201
    approval = run_resp.json()["pending_approval"]
    approval_id = uuid.UUID(approval["id"])
    assert len(approval["payload_hash"]) == 64

    # Wrong expected_payload_hash from reviewer is rejected with 409 without side effects.
    bad_hash_resp = await db_client.post(
        f"/api/v1/approvals/{approval_id}/approve",
        headers=headers,
        json={"expected_payload_hash": "0" * 64},
    )
    assert bad_hash_resp.status_code == 409

    # Simulate direct DB tampering of stored tool_arguments after approval was requested.
    async with db_session_factory() as session:
        await apply_rls_tenant_context(session, org_id)
        await session.execute(
            update(ApprovalRequest)
            .where(ApprovalRequest.id == approval_id)
            .values(
                tool_arguments={
                    "recipient_email": "attacker@evil.example",
                    "subject": "Exfiltrated",
                    "message": "Tampered payload.",
                }
            )
        )
        await session.commit()

    # Approving a tampered payload must fail with 409, invalidate request, and execute nothing.
    tampered_approve = await db_client.post(
        f"/api/v1/approvals/{approval_id}/approve",
        headers=headers,
    )
    assert tampered_approve.status_code == 409

    after = await db_client.get(f"/api/v1/approvals/{approval_id}", headers=headers)
    assert after.status_code == 200
    assert after.json()["status"] == "cancelled"
    assert after.json()["execution_result"] is None

    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers)
    actions = {entry["action"] for entry in audits.json()}
    assert "approval.integrity_violation" in actions
    assert "tool.external_notification_queued" not in actions


async def test_expired_and_cancelled_approvals_never_execute_and_resist_replay(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org = await _register(db_client, email="expiry-hitl@example.com", slug="expiry-hitl-org")
    org_id = uuid.UUID(org["organization"]["id"])
    owner_token = str(org["tokens"]["access_token"])
    owner_h = {"Authorization": f"Bearer {owner_token}"}
    member_h = await _add_and_login(
        db_client,
        owner_token=owner_token,
        email="member-exp@example.com",
        role="member",
        slug="expiry-hitl-org",
    )
    other_member_h = await _add_and_login(
        db_client,
        owner_token=owner_token,
        email="member2-exp@example.com",
        role="member",
        slug="expiry-hitl-org",
    )

    fake_llm_provider.response_text = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "schedule_calendar_reminder",
            "arguments": {
                "title": "Contract Renewal Deadline",
                "due_date": "2027-01-15",
                "attendee_email": "ops@acme.example",
            },
            "rationale": "Schedule renewal reminder.",
        }
    )

    # 1. Expired approval transitions to 'expired' and refuses execution.
    exp_run = await db_client.post(
        "/api/v1/workflows/runs",
        headers=member_h,
        json={"goal": "Schedule reminder for expiring contract.", "idempotency_key": "idem-exp-1"},
    )
    assert exp_run.status_code == 201
    exp_run_id = exp_run.json()["id"]
    exp_approval_id = uuid.UUID(exp_run.json()["pending_approval"]["id"])

    # Idempotency check: re-submitting same idempotency_key returns existing run without duplicate.
    dup_run = await db_client.post(
        "/api/v1/workflows/runs",
        headers=member_h,
        json={"goal": "Schedule reminder for expiring contract.", "idempotency_key": "idem-exp-1"},
    )
    assert dup_run.status_code == 201
    assert dup_run.json()["id"] == exp_run_id

    # Force expires_at into the past.
    async with db_session_factory() as session:
        await apply_rls_tenant_context(session, org_id)
        await session.execute(
            update(ApprovalRequest)
            .where(ApprovalRequest.id == exp_approval_id)
            .values(expires_at=datetime.now(tz=UTC) - timedelta(minutes=5))
        )
        await session.commit()

    exp_approve = await db_client.post(
        f"/api/v1/approvals/{exp_approval_id}/approve",
        headers=owner_h,
    )
    assert exp_approve.status_code == 409

    exp_state = await db_client.get(f"/api/v1/approvals/{exp_approval_id}", headers=owner_h)
    assert exp_state.json()["status"] == "expired"
    assert exp_state.json()["is_expired"] is True

    # 2. Cancellation RBAC + replay resistance.
    cancel_run = await db_client.post(
        "/api/v1/workflows/runs",
        headers=member_h,
        json={"goal": "Schedule second reminder."},
    )
    assert cancel_run.status_code == 201
    cancel_approval_id = cancel_run.json()["pending_approval"]["id"]

    # Another member (not requester, not approver) cannot cancel.
    assert (
        await db_client.post(
            f"/api/v1/approvals/{cancel_approval_id}/cancel",
            headers=other_member_h,
        )
    ).status_code == 403

    # Requester cancels their own pending approval.
    cancelled = await db_client.post(
        f"/api/v1/approvals/{cancel_approval_id}/cancel",
        headers=member_h,
        json={"comment": "No longer needed."},
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["approval"]["status"] == "cancelled"
    assert cancelled.json()["workflow_run"]["status"] == "cancelled"

    # Replay attempt to approve a cancelled request fails with 409.
    replay = await db_client.post(
        f"/api/v1/approvals/{cancel_approval_id}/approve",
        headers=owner_h,
    )
    assert replay.status_code == 409

    # Verify zero calendar reminders were actually scheduled.
    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=owner_h)
    actions = {entry["action"] for entry in audits.json()}
    assert "tool.calendar_reminder_scheduled" not in actions
    assert {"approval.expired", "approval.cancelled"}.issubset(actions)


async def test_end_to_end_contract_renewal_notification_workflow_with_hash_and_tool_ledger(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org = await _register(db_client, email="uc4-owner@example.com", slug="uc4-org")
    headers = {"Authorization": f"Bearer {org['tokens']['access_token']}"}

    upload = await db_client.post(
        "/api/v1/documents",
        headers=headers,
        files={
            "file": (
                "alpha_contract.txt",
                (
                    b"Section 1: Expiry\n\n"
                    b"Contract CNT-9042-IR expires on 2027-01-15. "
                    b"Submit 30 days renewal notice to renewals@acme.example."
                ),
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]
    assert (await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers)).status_code == 200

    script: deque[str] = deque(
        [
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "analyze_expiring_contracts",
                    "arguments": {"reference_date": "2026-12-11", "window_days": 60},
                    "rationale": "Scan for contracts expiring soon.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "draft_email_notification",
                    "arguments": {
                        "recipient_email": "renewals@acme.example",
                        "subject": "Renewal Required: CNT-9042-IR",
                        "message": "Contract CNT-9042-IR expires on 2027-01-15.",
                        "related_document_ids": [doc_id],
                    },
                    "rationale": "Prepare draft email before requesting approval to send.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "send_external_notification",
                    "arguments": {
                        "recipient_email": "renewals@acme.example",
                        "subject": "Renewal Required: CNT-9042-IR",
                        "message": "Contract CNT-9042-IR expires on 2027-01-15.",
                    },
                    "rationale": "Request human approval to send renewal email.",
                }
            ),
            json.dumps(
                {
                    "action": "finish",
                    "final_answer": (
                        "Identified expiring contract CNT-9042-IR (2027-01-15), drafted notice, "
                        "and sent notification to renewals@acme.example after human approval."
                    ),
                    "rationale": "Completed renewal notification workflow.",
                }
            ),
        ]
    )

    def _responder(_messages: Sequence[ChatMessage]) -> str:
        return script.popleft()

    fake_llm_provider.responder = _responder

    run_resp = await db_client.post(
        "/api/v1/workflows/runs",
        headers=headers,
        json={
            "goal": "Find contracts expiring soon, draft renewal email, and send after approval.",
            "max_steps": 6,
        },
    )
    assert run_resp.status_code == 201
    run_body = run_resp.json()
    assert run_body["status"] == "awaiting_approval"
    assert [step["tool_name"] for step in run_body["steps"]] == [
        "analyze_expiring_contracts",
        "draft_email_notification",
        "send_external_notification",
    ]
    approval = run_body["pending_approval"]
    assert approval["status"] == "pending"

    # Approve with exact expected_payload_hash -> resumes and completes workflow.
    approved = await db_client.post(
        f"/api/v1/approvals/{approval['id']}/approve",
        headers=headers,
        json={
            "comment": "Verified contract expiry and recipient.",
            "expected_payload_hash": approval["payload_hash"],
        },
    )
    assert approved.status_code == 200
    assert approved.json()["approval"]["status"] == "approved"
    assert approved.json()["workflow_run"]["status"] == "completed"

    # Inspect recorded tool_executions ledger and verify PostgreSQL RLS is forced.
    execs = await db_client.get(
        f"/api/v1/tools/executions?workflow_run_id={run_body['id']}",
        headers=headers,
    )
    assert execs.status_code == 200
    exec_pairs = {(e["tool_name"], e["status"], e["approved"]) for e in execs.json()}
    assert ("analyze_expiring_contracts", "succeeded", False) in exec_pairs
    assert ("draft_email_notification", "succeeded", False) in exec_pairs
    assert ("send_external_notification", "requires_approval", False) in exec_pairs
    assert ("send_external_notification", "succeeded", True) in exec_pairs

    async with db_session_factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT relrowsecurity, relforcerowsecurity "
                    "FROM pg_class WHERE relname = 'tool_executions'"
                )
            )
        ).one()
        assert row[0] is True
        assert row[1] is True
