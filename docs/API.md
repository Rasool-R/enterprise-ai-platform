# REST API Reference

Interactive OpenAPI / Swagger documentation is served at `GET /docs` and `GET /openapi.json`.
All protected routes require `Authorization: Bearer <access_token>`. Error payloads follow a uniform JSON envelope (`error_code`, `message`, `request_id`).

## System & Observability

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Process liveness probe |
| `GET` | `/ready` | Public | PostgreSQL (`pgvector`) and Redis readiness probe |
| `GET` | `/metrics` | Public | Prometheus exposition metrics |

## Authentication & Tenancy

| Method | Path | Role | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/auth/register` | Public | Register owner user and organization |
| `POST` | `/api/v1/auth/login` | Public | Authenticate and issue JWT access/refresh pair |
| `POST` | `/api/v1/auth/refresh` | Public | Rotate tokens with live membership verification |
| `GET` | `/api/v1/users/me` | Any | Current authenticated user and active role |
| `DELETE` | `/api/v1/users/me` | Any (non-sole-owner) | Erase user account, memberships, and private conversations |
| `GET/PATCH` | `/api/v1/organizations/current` | Any / Admin+ | Inspect or rename active organization |
| `DELETE` | `/api/v1/organizations/current` | Owner | Confirm `confirm_slug` and erase organization + binaries |
| `GET/POST/PATCH` | `/api/v1/organizations/current/members` | Member+ / Admin+ | List, invite/add, or update RBAC memberships |
| `GET` | `/api/v1/organizations/current/audit-logs` | Admin+ | Inspect content-free security audit logs |
| `GET` | `/api/v1/organizations/current/retention` | Any | View data retention periods and GDPR-style scope |
| `POST` | `/api/v1/organizations/current/retention/purge` | Admin+ | Simulate (`dry_run`) or purge expired tenant records |

## Document Ingestion & Background Jobs

| Method | Path | Role | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/documents` | Member+ | Upload validated PDF, DOCX, XLSX, CSV, or TXT file |
| `GET` | `/api/v1/documents` | Any | List tenant documents (optional `status` filter) |
| `GET/DELETE` | `/api/v1/documents/{id}` | Any / Admin+ | Inspect metadata or erase document, chunks, vectors, binary |
| `POST` | `/api/v1/documents/{id}/ingest` | Member+ | Run synchronous extraction, OCR fallback, chunking, embedding |
| `POST` | `/api/v1/documents/{id}/ingest/async` | Member+ | Enqueue idempotent Celery background ingestion (`202`) |
| `GET` | `/api/v1/documents/{id}/chunks` | Any | Inspect chunks with page, section, and character offsets |
| `GET` | `/api/v1/documents/{id}/jobs` | Any | List background ingestion jobs for one document |
| `GET` | `/api/v1/jobs` / `/api/v1/jobs/{job_id}` | Any | List or inspect tenant background ingestion jobs |

## Grounded RAG, Conversations & Structured Analysis

| Method | Path | Role | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/rag/query` | Any | Dense, keyword (FTS), or hybrid RRF + reranked cited QA |
| `POST` | `/api/v1/rag/query/stream` | Any | Citation-verified SSE streaming (`status`, `delta`, `final`, `done`) |
| `POST/GET` | `/api/v1/conversations` | Any | Create or list private user-owned conversations |
| `GET/DELETE` | `/api/v1/conversations/{id}` | Owner user | Inspect ordered turns + rolling summary, or delete thread |
| `POST` | `/api/v1/conversations/{id}/messages` | Owner user | Send follow-up turn with rewriting and token-budgeted memory |
| `POST` | `/api/v1/conversations/{id}/messages/stream` | Owner user | Stream conversation reply over SSE |
| `POST` | `/api/v1/analysis/contracts/expiring` | Any | Gregorian/Shamsi contract expiry report with validated dates |
| `POST` | `/api/v1/analysis/proposals/compare` | Any | Multi-proposal comparison matrix with per-cell citations |

## MCP-Compatible Tools, Workflows & HITL Approvals

| Method | Path | Role | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/tools` | Any | Discover permitted tools in MCP JSON-Schema format |
| `GET` | `/api/v1/tools/executions` | Any | Inspect content-free tool execution ledger |
| `POST` | `/api/v1/tools/{name}/execute` | Tool RBAC | Run read-only tool; high-impact tools return `requires_approval=true` |
| `POST/GET` | `/api/v1/workflows/runs` | Member+ / Any | Start (with optional `idempotency_key`) or list LangGraph runs |
| `GET` | `/api/v1/workflows/runs/{id}` | Any | Inspect run status, tool activity trace, and pending approval |
| `POST` | `/api/v1/workflows/runs/{id}/cancel` | Creator / Approver+ | Cancel active or paused run and pending approval |
| `GET` | `/api/v1/approvals` / `/{id}` | Member+ | List or inspect HITL requests (SHA-256 hash + expiry) |
| `POST` | `/api/v1/approvals/{id}/approve` | Approver+ | Re-verify hash/expiry, execute tool, and resume workflow |
| `POST` | `/api/v1/approvals/{id}/reject` | Approver+ | Reject tool proposal and halt workflow with zero side effects |
| `POST` | `/api/v1/approvals/{id}/cancel` | Requester / Approver+ | Cancel pending approval with zero side effects |