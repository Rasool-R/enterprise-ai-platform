"""Database integration tests for contract expiry analysis and CrossDocument proposal comparison."""

import json
from collections.abc import Sequence
from typing import Any, cast

import pytest
from app.llm.chat import ChatMessage
from httpx import AsyncClient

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


async def _upload_and_ingest(
    client: AsyncClient,
    *,
    headers: dict[str, str],
    filename: str,
    content: str,
) -> str:
    upload = await client.post(
        "/api/v1/documents",
        headers=headers,
        files={"file": (filename, content.encode("utf-8"), "text/plain")},
    )
    assert upload.status_code == 201
    doc_id = str(upload.json()["id"])

    ingest = await client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers)
    assert ingest.status_code == 200
    assert ingest.json()["status"] == "ready"
    return doc_id


async def test_contract_expiry_analysis_bilingual_windows_and_tenant_isolation(
    db_client: AsyncClient,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org_a = await _register(db_client, email="contract-a@example.com", slug="contract-org-a")
    org_b = await _register(db_client, email="contract-b@example.com", slug="contract-org-b")
    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    en_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="alpha_cloud_contract.txt",
        content=(
            "Section 1: Term\n\n"
            "Contract CNT-9042-IR with Alpha Cloud expires on 2027-01-15. "
            "Provide 30 days advance notice to renewals@acme.example."
        ),
    )
    fa_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="pars_support_fa.txt",
        content=(
            "ماده ۱: مدت قرارداد\n\n"
            "قرارداد پشتیبانی شرکت پارس با کد PRS-405 در تاریخ ۱۴۰۵/۱۲/۲۹ منقضی می‌شود "
            "و تمدید آن نیازمند اطلاع ۳۰ روز پیش از انقضا است."
        ),
    )
    expired_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="legacy_hosting.txt",
        content="Section 1: Expiry\n\nLegacy hosting contract expired; end date 2026-10-01.",
    )

    # 100-day window from 2026-12-11 catches both 2027-01-15 (35d) and 1405/12/29 -> 2027-03-20 (99d).
    resp = await db_client.post(
        "/api/v1/analysis/contracts/expiring",
        headers=headers_a,
        json={
            "reference_date": "2026-12-11",
            "window_days": 100,
            "use_llm_fallback": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_documents_scanned"] == 3
    assert body["expiring_count"] == 2
    assert body["expired_count"] == 1
    assert body["usage"]["total_tokens"] == 0
    assert fake_llm_provider.calls == []

    by_id = {row["document_id"]: row for row in body["contracts"]}
    assert by_id[en_id]["status"] == "expiring_within_window"
    assert by_id[en_id]["days_until_expiry"] == 35
    assert by_id[en_id]["owner_email"] == "renewals@acme.example"
    assert by_id[en_id]["evidence"]["filename"] == "alpha_cloud_contract.txt"

    assert by_id[fa_id]["status"] == "expiring_within_window"
    assert by_id[fa_id]["source_calendar"] == "shamsi"
    assert by_id[fa_id]["expiry_date_shamsi"] == "1405/12/29"
    assert by_id[fa_id]["expiry_date_gregorian"] == "2027-03-20"
    assert by_id[fa_id]["days_until_expiry"] == 99

    assert by_id[expired_id]["status"] == "expired"
    assert by_id[expired_id]["days_until_expiry"] < 0

    # Narrow 60-day window excludes 1405/12/29 (99d) when include_non_expiring=False.
    narrow = await db_client.post(
        "/api/v1/analysis/contracts/expiring",
        headers=headers_a,
        json={
            "reference_date": "2026-12-11",
            "window_days": 60,
            "include_non_expiring": False,
        },
    )
    assert narrow.status_code == 200
    assert narrow.json()["expiring_count"] == 1
    assert {r["document_id"] for r in narrow.json()["contracts"]} == {en_id, expired_id}

    # Cross-tenant isolation: Org B sees zero contracts and gets 404 for Org A document IDs.
    org_b_scan = await db_client.post(
        "/api/v1/analysis/contracts/expiring",
        headers=headers_b,
        json={"reference_date": "2026-12-11", "window_days": 100},
    )
    assert org_b_scan.status_code == 200
    assert org_b_scan.json()["total_documents_scanned"] == 0

    org_b_targeted = await db_client.post(
        "/api/v1/analysis/contracts/expiring",
        headers=headers_b,
        json={"document_ids": [en_id]},
    )
    assert org_b_targeted.status_code == 404


async def test_cross_document_proposal_comparison_with_evidence_and_isolation(
    db_client: AsyncClient,
    fake_llm_provider: FakeLLMProvider,
) -> None:
    org_a = await _register(db_client, email="prop-a@example.com", slug="prop-org-a")
    org_b = await _register(db_client, email="prop-b@example.com", slug="prop-org-b")
    headers_a = {"Authorization": f"Bearer {org_a['tokens']['access_token']}"}
    headers_b = {"Authorization": f"Bearer {org_b['tokens']['access_token']}"}

    prop_1_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="proposal_alpha.txt",
        content=(
            "Section 1: Pricing\n\n"
            "Vendor Alpha proposes annual cloud hosting pricing of 45000 USD.\n\n"
            "Section 2: Uptime SLA\n\n"
            "Vendor Alpha commits to 99.9% uptime SLA availability."
        ),
    )
    prop_2_id = await _upload_and_ingest(
        db_client,
        headers=headers_a,
        filename="proposal_beta.txt",
        content=(
            "Section 1: Pricing\n\n"
            "Vendor Beta proposes annual cloud hosting pricing of 38000 USD.\n\n"
            "Section 2: Uptime SLA\n\n"
            "Vendor Beta commits to 99.5% uptime SLA availability."
        ),
    )

    def _responder(messages: Sequence[ChatMessage]) -> str:
        prompt = messages[-1].content
        if "proposal_alpha.txt" in prompt and "Pricing" in prompt:
            return json.dumps(
                {
                    "assessment": "Vendor Alpha prices annual hosting at 45,000 USD [1].",
                    "key_value": "45,000 USD/year",
                    "insufficient_evidence": False,
                }
            )
        if "proposal_beta.txt" in prompt and "Pricing" in prompt:
            return json.dumps(
                {
                    "assessment": "Vendor Beta prices annual hosting at 38,000 USD [1].",
                    "key_value": "38,000 USD/year",
                    "insufficient_evidence": False,
                }
            )
        if "proposal_alpha.txt" in prompt and "Uptime SLA" in prompt:
            return json.dumps(
                {
                    "assessment": "Vendor Alpha offers 99.9% uptime SLA [1].",
                    "key_value": "99.9%",
                    "insufficient_evidence": False,
                }
            )
        if "proposal_beta.txt" in prompt and "Uptime SLA" in prompt:
            return json.dumps(
                {
                    "assessment": "Vendor Beta offers 99.5% uptime SLA [1].",
                    "key_value": "99.5%",
                    "insufficient_evidence": False,
                }
            )
        return json.dumps(
            {
                "assessment": "INSUFFICIENT_EVIDENCE: Not covered in proposal.",
                "key_value": None,
                "insufficient_evidence": True,
            }
        )

    fake_llm_provider.responder = _responder

    resp = await db_client.post(
        "/api/v1/analysis/proposals/compare",
        headers=headers_a,
        json={
            "document_ids": [prop_1_id, prop_2_id],
            "criteria": ["Annual Pricing", "Uptime SLA", "ISO 27001 Certification"],
            "retrieval_mode": "keyword",
            "use_reranker": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prompt_id"] == "proposal_comparison"
    assert body["prompt_version"] == "1.0.0"
    assert len(body["documents"]) == 2
    assert len(body["criteria_matrix"]) == 3

    for doc_row in body["documents"]:
        assert doc_row["grounded_criteria_count"] == 2
        assert doc_row["insufficient_evidence_count"] == 1

    matrix_by_criterion = {row["criterion"]: row["entries"] for row in body["criteria_matrix"]}
    pricing_entries = {e["document_id"]: e for e in matrix_by_criterion["Annual Pricing"]}
    assert pricing_entries[prop_1_id]["key_value"] == "45,000 USD/year"
    assert pricing_entries[prop_1_id]["citations"][0]["document_id"] == prop_1_id
    assert pricing_entries[prop_2_id]["key_value"] == "38,000 USD/year"
    assert pricing_entries[prop_2_id]["citations"][0]["document_id"] == prop_2_id

    iso_entries = matrix_by_criterion["ISO 27001 Certification"]
    assert all(entry["insufficient_evidence"] is True for entry in iso_entries)
    assert all(entry["grounded"] is False for entry in iso_entries)

    # Cross-tenant isolation: Org B cannot compare Org A's proposals.
    cross = await db_client.post(
        "/api/v1/analysis/proposals/compare",
        headers=headers_b,
        json={
            "document_ids": [prop_1_id, prop_2_id],
            "criteria": ["Annual Pricing"],
        },
    )
    assert cross.status_code == 404

    # Verify content-free audit trail records comparison event.
    audits = await db_client.get("/api/v1/organizations/current/audit-logs", headers=headers_a)
    assert audits.status_code == 200
    actions = {entry["action"] for entry in audits.json()}
    assert "analysis.proposals_compared" in actions
