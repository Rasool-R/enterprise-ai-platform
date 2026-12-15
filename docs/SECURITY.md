# Security Architecture & Threat Model

## Security Controls

### 1. Authentication, Session Integrity & Rate Limiting
- Passwords use **Argon2id** (`argon2-cffi`). HS256 access/refresh JWTs enforce token `type` claims and live PostgreSQL membership checks so role downgrades or deactivation take effect immediately.
- Tiered `RateLimitMiddleware` applies atomic fixed-window Redis limits (with configurable fail-open/fail-closed behavior and `X-RateLimit-*`/`Retry-After` headers) across `auth` (by client IP), `ai` (`/rag`, `/conversations`, `/workflows`, `/analysis` by verified `org_id:user_id`), and `default` tiers.
- Startup validation blocks `ENVIRONMENT=production` from running with `DEBUG=true`, default DB credentials, or the default development JWT secret.

### 2. RBAC Permission Matrix

| Capability | Viewer | Member | Approver | Admin | Owner |
| --- | :---: | :---: | :---: | :---: | :---: |
| Read org/documents/jobs, query & stream RAG, manage own conversations, run analysis | Yes | Yes | Yes | Yes | Yes |
| Upload/ingest documents (sync/async), start workflows, view members & approval queue | No | Yes | Yes | Yes | Yes |
| Approve / reject HITL requests & execute approved tools | No | No | Yes | Yes | Yes |
| Delete documents, manage org/non-owner members, view audit logs, purge retention data | No | No | No | Yes | Yes |
| Assign/modify Owner role, erase entire organization (`confirm_slug`) | No | No | No | No | Yes |

Last-owner protection blocks demoting, deactivating, or self-deleting the sole active `owner` of an organization.

### 3. Multi-Tenant Isolation & PostgreSQL RLS
- `TenantScopedRepository` scopes every read/write by `organization_id` and `get_tenant_context` executes transaction-local `set_config('app.current_organization_id', :org_id, true)`.
- Forced PostgreSQL RLS (`ENABLE` + `FORCE ROW LEVEL SECURITY`) protects `audit_logs`, `documents`, `document_chunks`, `chunk_embeddings`, `ingestion_jobs`, `conversations`, `conversation_messages`, `workflow_runs`, `approval_requests`, and `tool_executions`.
- Private conversations further enforce `user_id == tenant.user_id` so users within the same organization cannot read each other's threads.

### 4. Upload, Prompt-Injection & HITL Defenses
- Uploads enforce streaming byte caps (`413`), path-traversal filename sanitization, binary header/OOXML inspection, archive size limits, and VBA macro blocking (`vbaProject.bin`).
- Retrieved excerpts and conversation history are isolated inside untrusted XML delimiters (`<evidence>`, `<source>`, `<conversation_context>`). Uncited RAG/comparison claims are downgraded to `insufficient_evidence=true`.
- High-impact tools (`create_compliance_ticket`, `send_external_notification`, `schedule_calendar_reminder`) require `approved=True` inside `ToolRegistry.execute` (direct API execution always forces `approved=False`), enforce timeouts and org/role allowlists, and log to `tool_executions`.
- HITL approvals bind a canonical SHA-256 `payload_hash` to `(organization_id, workflow_run_id, tool_name, tool_arguments)` plus `expires_at`. Re-verification before execution rejects tampered payloads (`approval.integrity_violation`), expired requests (`expired`), cancelled requests (`cancelled`), and replay attempts (`409`).

### 5. Privacy, Redacted Tracing, Retention & Erasure Scope
- `AuditService` and `app/core/tracing.py` automatically redact credentials (`password`, `secret`, `api_key`, `authorization`, `Bearer` tokens) and document content (`<evidence>`, `document_content`, `excerpt`, `raw_text`). Optional LangSmith tracing is off by default and always enforces document-content redaction when enabled.
- **Implemented GDPR-Style Controls:** complete document deletion (`DELETE /documents/{id}`), user self-erasure (`DELETE /users/me`), owner-confirmed organization erasure (`DELETE /organizations/current`, removing DB rows, raw binaries, and rate-limit caches), and configurable data retention purges (`GET/POST /organizations/current/retention`).
- **Not Yet Implemented:** scheduled background retention purge daemon (currently admin-triggered), machine-readable user data export bundles (ZIP/JSON), and cryptographic erasure inside point-in-time PostgreSQL backup snapshots.

## Threat Model & Risk Register

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Cross-tenant or cross-user leakage | Low | Critical | Repository scoping + forced PostgreSQL RLS + user-owned conversation checks + cross-tenant tests |
| Indirect prompt injection in documents | Medium | High | Untrusted `<evidence>` framing, mandatory citation gate, HITL approval for side-effect tools |
| Approval bypass, payload tampering, or replay | Low | Critical | SHA-256 `payload_hash` re-verification, `expires_at`, `approved=False` direct-call invariant, `409` state machine |
| API / LLM cost abuse | Medium | Medium | Tiered Redis rate limiting, context token budgets, `max_steps` caps, short-circuit on empty retrieval |
| Sensitive content leakage to logs or traces | Low | High | Content-free `AuditService` + recursive `<evidence>`/secret redaction in Langfuse and LangSmith adapters |
| Malicious file uploads (macros, zip bombs, executables) | Medium | High | Content-based type detection, macro/archive guards, traversal-safe UUID storage keys |
| Dependency vulnerabilities | Medium | High | Pinned versions + automated CI `pip-audit` and `npm audit` job |