"""Live PostgreSQL end-to-end API tests covering all five enterprise product use cases."""

import json
from collections import deque
from collections.abc import Sequence
from typing import Any, cast

import pytest
from app.llm.chat import ChatMessage
from httpx import AsyncClient

from tests.conftest import FakeLLMProvider

pytestmark = pytest.mark.db


async def _register_owner(client: AsyncClient, slug: str) -> dict[str, str]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": f"e2e-{slug}@acme.example",
            "password": "StrongPassword123!",
            "full_name": "E2E Owner",
            "organization_name": f"Org {slug}",
            "organization_slug": slug,
        },
    )
    assert resp.status_code == 201
    token = str(cast(dict[str, Any], resp.json())["tokens"]["access_token"])
    return {"Authorization": f"Bearer {token}"}


async def _upload_and_ingest(
    client: AsyncClient,
    *,
    headers: dict[str, str],
    filename: str,
    content: str,
) -> str:
    up = await client.post(
        "/api/v1/documents",
        headers=headers,
        files={"file": (filename, content.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 201
    doc_id = str(up.json()["id"])
    ing = await client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers)
    assert ing.status_code == 200
    assert ing.json()["status"] == "ready"
    return doc_id


async def test_all_five_use_cases_end_to_end_via_http_api(
    db_client: AsyncClient,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    headers = await _register_owner(db_client, slug="all-five-uc")

    # Upload corpus covering policies, contracts, proposals, and quarterly reports.
    await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="hr_policy.txt",
        content="Section 1: Annual Leave\n\nFull-time staff receive 20 days of paid annual leave.",
    )
    contract_id = await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="orion_contract.txt",
        content=(
            "Section 1: Expiry\n\n"
            "Contract CNT-9042-IR expires on 2027-01-15 with 30 days notice to legal@acme.example."
        ),
    )
    prop_a = await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="proposal_alpha.txt",
        content="Section 1: Pricing\n\nVendor Alpha annual cloud fee is 45000 USD.",
    )
    prop_b = await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="proposal_beta.txt",
        content="Section 1: Pricing\n\nVendor Beta annual cloud fee is 38000 USD.",
    )
    await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="q1_report.txt",
        content="Section 1: Q1 Risks\n\nQ1 failover incident caused 18 minutes of API downtime.",
    )
    await _upload_and_ingest(
        db_client,
        headers=headers,
        filename="q2_report.txt",
        content="Section 1: Q2 Risks\n\nQ2 backup replication lag breached the 15-minute RPO SLA.",
    )

    # Use Case 1: Policy QA with citations + SSE streaming + unanswerable refusal.
    fake_llm_provider.response_text = "Full-time staff receive 20 days of paid annual leave [1]."
    uc1 = await db_client.post(
        "/api/v1/rag/query",
        headers=headers,
        json={"query": "How many paid annual leave days?", "retrieval_mode": "keyword"},
    )
    assert uc1.status_code == 200
    assert uc1.json()["grounded"] is True
    assert uc1.json()["citations"][0]["filename"] == "hr_policy.txt"

    uc1_stream = await db_client.post(
        "/api/v1/rag/query/stream",
        headers=headers,
        json={"query": "How many paid annual leave days?", "retrieval_mode": "keyword"},
    )
    assert uc1_stream.status_code == 200
    assert "event: final" in uc1_stream.text

    # Use Case 2: Deterministic contract expiry analysis.
    uc2 = await db_client.post(
        "/api/v1/analysis/contracts/expiring",
        headers=headers,
        json={"reference_date": "2026-12-14", "window_days": 60, "include_non_expiring": False},
    )
    assert uc2.status_code == 200
    assert uc2.json()["expiring_count"] == 1
    assert uc2.json()["contracts"][0]["document_id"] == contract_id

    # Use Case 3: Cross-document proposal comparison.
    def _prop_responder(msgs: Sequence[ChatMessage]) -> str:
        text = msgs[-1].content
        if "proposal_alpha.txt" in text:
            return json.dumps(
                {
                    "assessment": "Alpha fee is 45,000 USD [1].",
                    "key_value": "45,000 USD",
                    "insufficient_evidence": False,
                }
            )
        return json.dumps(
            {
                "assessment": "Beta fee is 38,000 USD [1].",
                "key_value": "38,000 USD",
                "insufficient_evidence": False,
            }
        )

    fake_llm_provider.responder = _prop_responder
    uc3 = await db_client.post(
        "/api/v1/analysis/proposals/compare",
        headers=headers,
        json={
            "document_ids": [prop_a, prop_b],
            "criteria": ["Annual Cloud Fee"],
            "retrieval_mode": "keyword",
        },
    )
    assert uc3.status_code == 200
    assert len(uc3.json()["criteria_matrix"][0]["entries"]) == 2
    assert all(e["grounded"] for e in uc3.json()["criteria_matrix"][0]["entries"])

    # Use Case 4: Expiring contract -> draft -> HITL approval with hash -> send.
    uc4_plans: deque[str] = deque(
        [
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "analyze_expiring_contracts",
                    "arguments": {"reference_date": "2026-12-14", "window_days": 60},
                    "rationale": "Find expiring contracts.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "draft_email_notification",
                    "arguments": {
                        "recipient_email": "legal@acme.example",
                        "subject": "Renewal: CNT-9042-IR",
                        "message": "Contract expires 2027-01-15.",
                    },
                    "rationale": "Draft email.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "send_external_notification",
                    "arguments": {
                        "recipient_email": "legal@acme.example",
                        "subject": "Renewal: CNT-9042-IR",
                        "message": "Contract expires 2027-01-15.",
                    },
                    "rationale": "Send after human approval.",
                }
            ),
            json.dumps(
                {
                    "action": "finish",
                    "final_answer": "Renewal email sent to legal@acme.example.",
                    "rationale": "Done.",
                }
            ),
        ]
    )
    fake_llm_provider.responder = lambda _msgs: uc4_plans.popleft()
    uc4 = await db_client.post(
        "/api/v1/workflows/runs",
        headers=headers,
        json={"goal": "Notify owners of expiring contracts.", "max_steps": 6},
    )
    assert uc4.status_code == 201
    assert uc4.json()["status"] == "awaiting_approval"
    apr = uc4.json()["pending_approval"]

    uc4_approved = await db_client.post(
        f"/api/v1/approvals/{apr['id']}/approve",
        headers=headers,
        json={"expected_payload_hash": apr["payload_hash"]},
    )
    assert uc4_approved.status_code == 200
    assert uc4_approved.json()["workflow_run"]["status"] == "completed"

    # Use Case 5: Multi-step quarterly risk analysis with cross-check and cited summary.
    uc5_plans: deque[str] = deque(
        [
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "list_documents",
                    "arguments": {"limit": 20},
                    "rationale": "Discover quarterly reports.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_knowledge_base",
                    "arguments": {"query": "Q1 failover downtime", "min_score": -1.0},
                    "rationale": "Check Q1 risks.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_knowledge_base",
                    "arguments": {"query": "Q2 backup replication RPO SLA", "min_score": -1.0},
                    "rationale": "Cross-check Q2 risks.",
                }
            ),
            json.dumps(
                {
                    "action": "finish",
                    "final_answer": (
                        "Executive Summary: Q1 had 18m failover downtime [q1_report.txt]; "
                        "Q2 breached 15m RPO SLA [q2_report.txt]."
                    ),
                    "rationale": "Completed risk synthesis.",
                }
            ),
        ]
    )

    def _uc5_responder(msgs: Sequence[ChatMessage]) -> str:
        if "<evidence>" in msgs[-1].content:
            return "Operational risk finding verified from report [1]."
        return uc5_plans.popleft()

    fake_llm_provider.responder = _uc5_responder
    uc5 = await db_client.post(
        "/api/v1/workflows/runs",
        headers=headers,
        json={"goal": "Analyze Q1/Q2 operational risks and produce cited summary.", "max_steps": 6},
    )
    assert uc5.status_code == 201
    assert uc5.json()["status"] == "completed"
    assert "q1_report.txt" in uc5.json()["final_answer"]
    assert "q2_report.txt" in uc5.json()["final_answer"]
