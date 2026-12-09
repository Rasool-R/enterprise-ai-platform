# Security Architecture & Threat Model

## Security Controls

### 1. Authentication & Session Integrity

* Passwords are hashed with **Argon2id** (`argon2-cffi`).
* Access and refresh tokens use HS256 JWTs with distinct `type` claims (`access` vs `refresh`), rejecting `alg: none`, tampered payloads, expired tokens, wrong secrets, and refresh tokens presented as access tokens.
* Every protected route resolves live user and membership status from PostgreSQL via `get_tenant_context`, so role downgrades or membership deactivation take effect immediately even before token expiry.
* Startup configuration validation prevents `ENVIRONMENT=production` from running with `DEBUG=true`, default database credentials, or the default development JWT secret.

### 2. RBAC Permission Matrix

| Capability | Viewer | Member | Approver | Admin | Owner |
| --- | :---: | :---: | :---: | :---: | :---: |
| Read organization & documents, query RAG | Yes | Yes | Yes | Yes | Yes |
| Upload & ingest documents, start workflows, view members | No | Yes | Yes | Yes | Yes |
| Read approval queue | No | Yes | Yes | Yes | Yes |
| Approve / reject HITL requests & execute approved tools | No | No | Yes | Yes | Yes |
| Delete documents, manage org & non-owner members, view audit logs | No | No | No | Yes | Yes |
| Assign/modify Owner role | No | No | No | No | Yes |

Last-owner protection prevents demoting or deactivating the final active `owner` in an organization.

### 3. Multi-Tenant Isolation & PostgreSQL RLS

* All tenant-owned tables inherit `organization_id` and are queried through `TenantScopedRepository`, which blocks cross-tenant writes (`ForbiddenError`) and scopes every read/delete.
* `get_tenant_context` executes `SELECT set_config('app.current_organization_id', :org_id, true)` transaction-locally.
* `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` policies are applied on `audit_logs`, `documents`, `document_chunks`, `chunk_embeddings`, `workflow_runs`, and `approval_requests`.

### 4. Upload & File Security

* Streams are read incrementally and aborted immediately if `MAX_UPLOAD_SIZE_BYTES` is exceeded (`413`).
* Filenames are sanitized against path traversal and control characters; binary storage keys use UUID paths (`<org_id>/<doc_id>/original.<ext>`).
* File types are detected strictly from binary headers and OOXML ZIP contents rather than trusting `Content-Type` headers. Executables (`MZ`, `ELF`, Mach-O, shebangs), spoofed extensions, zip-slip paths, excessive archive sizes, and VBA macro payloads (`vbaProject.bin`) are rejected.

### 5. Prompt Injection & Tool Authorization Defenses

* Retrieved chunks are enclosed inside `<evidence>` / `<source>` XML delimiters and explicitly marked as untrusted data in the system prompt.
* Uncited or hijacked RAG responses lacking valid `[N]` source references are downgraded to `insufficient_evidence=true`.
* High-impact tools (`create_compliance_ticket`, `send_external_notification`) require `approved=True` inside `ToolRegistry.execute`. Direct `/api/v1/tools/{name}/execute` calls always pass `approved=False`, making HITL bypass impossible via direct tool invocation or prompt injection.

### 6. Privacy, Audit Logging & Data Deletion

* `AuditService` records operational metadata (actor, action, resource, request ID, token/cost totals) and automatically redacts sensitive or content-bearing keys (`password`, `secret`, `token`, `api_key`, `document_content`, `raw_text`, `body`).
* `DELETE /api/v1/documents/{id}` cascades deletion across PostgreSQL (`documents`, `document_chunks`, `chunk_embeddings`), removes the raw binary file from storage, and records a content-free audit event.
* **GDPR-Style Scope:** Document-level erasure and content-free audit trails are implemented. Full user/organization self-service erasure endpoints, automated retention schedules, and data export bundles are not yet implemented and remain planned enhancements.

## Threat Model & Risk Register

| Risk | Likelihood | Impact | Current Mitigation |
| --- | --- | --- | --- |
| Cross-tenant data leakage | Low | Critical | Repository scoping + forced PostgreSQL RLS + cross-tenant integration tests |
| Indirect prompt injection in uploaded documents | Medium | High | Untrusted `<evidence>` framing, citation gate, mandatory HITL approval for side-effect tools |
| Unauthorized tool execution / approval bypass | Low | Critical | RBAC checks in routes and `ToolRegistry`, `approved=False` default on direct calls, double-decision `409` guard |
| Malicious file uploads (macros, zip bombs, executables) | Medium | High | Content-based magic/ZIP inspection, macro blocking, archive entry/size caps, traversal-safe local storage |
| LLM cost overruns | Medium | Medium | Hard `max_steps` workflow caps, `max_tokens` limits, short-circuit on zero retrieval, Prometheus cost counters |
| Persian retrieval degradation | Medium | Medium | Dedicated Persian Unicode/ZWNJ/digit normalization + bilingual offline evaluation dataset |
| Non-superuser DB role deployment gap | Medium | High | Documented least-privilege DB role requirement; RLS tests verify behavior under `NOSUPERUSER NOBYPASSRLS` |