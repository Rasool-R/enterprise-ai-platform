# Example Workflows & Analytical Requests

Reproducible HTTP request payloads demonstrating the platform's core enterprise use cases.

## 1. Grounded Bilingual Policy Q&A (Hybrid RRF + Reranker)

```json
POST /api/v1/rag/query
{
  "query": "How many paid annual leave days do full-time employees receive?",
  "top_k": 5,
  "retrieval_mode": "hybrid",
  "use_reranker": true
}
```

Streaming equivalent: `POST /api/v1/rag/query/stream` (`Accept: text/event-stream`).

## 2. Deterministic Contract Expiry Analysis (Gregorian & Shamsi)

```json
POST /api/v1/analysis/contracts/expiring
{
  "window_days": 90,
  "reference_date": "2026-12-14",
  "include_non_expiring": true,
  "use_llm_fallback": true
}
```

## 3. Cross-Document Proposal Comparison

```json
POST /api/v1/analysis/proposals/compare
{
  "document_ids": ["<proposal-alpha-uuid>", "<proposal-beta-uuid>"],
  "criteria": ["Annual Pricing", "Uptime SLA", "ISO 27001 Certification"],
  "retrieval_mode": "hybrid",
  "use_reranker": true
}
```

## 4. Contract Renewal Notification Workflow with HITL Approval

```json
POST /api/v1/workflows/runs
{
  "goal": "Find contracts expiring in the next 60 days, identify owners, draft renewal emails, and send after human approval.",
  "max_steps": 6,
  "idempotency_key": "renewal-sweep-2026-12"
}
```

Approve the paused request with payload hash binding:

```json
POST /api/v1/approvals/<approval-uuid>/approve
{
  "comment": "Verified recipient and contract expiry date.",
  "expected_payload_hash": "<64-char-sha256-from-approval-record>"
}
```

## 5. Multi-Step Quarterly Risk Synthesis Workflow

```json
POST /api/v1/workflows/runs
{
  "goal": "Review Q1 and Q2 operational reports, cross-check recurring reliability risks, and produce a cited executive summary.",
  "max_steps": 6
}
```