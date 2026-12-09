# Enterprise AI Knowledge & Workflow Platform

A multi-tenant, production-oriented enterprise AI platform for ingesting internal documents, answering bilingual (English and Persian) questions with verifiable citations, and running bounded agentic workflows with Human-in-the-Loop (HITL) approval gates.

## Problem Statement

Enterprise teams hold policies, contracts, and proposals across disconnected documents while needing reliable answers and automated operational follow-ups. Generic chatbots fail in enterprise settings because they lack tenant boundaries, hallucinate without traceable citations, and cannot safely execute sensitive business actions.

This platform addresses those gaps by combining:

* Strict multi-tenant isolation at both the application repository layer and PostgreSQL Row-Level Security (RLS).
* Grounded Retrieval-Augmented Generation (RAG) with exact page, section, and character-offset citations plus explicit `insufficient_evidence` refusal.
* Stateful LangGraph workflow orchestration over strictly typed, MCP-compatible tools with mandatory human authorization before high-impact side effects.

## Key Features

* **Multi-Tenant Auth & RBAC:** Argon2id password hashing, HS256 JWT access/refresh tokens with immediate revocation on role downgrade or deactivation, and five organization roles (`owner`, `admin`, `approver`, `member`, `viewer`).
* **Database-Enforced Tenant Isolation:** `TenantScopedRepository` paired with forced PostgreSQL Row-Level Security across `audit_logs`, `documents`, `document_chunks`, `chunk_embeddings`, `workflow_runs`, and `approval_requests`.
* **Validated Document Ingestion:** Content-based file type detection, upload size caps, OOXML macro/archive guards, per-tenant SHA-256 deduplication, PyMuPDF PDF extraction (flagging empty pages for OCR), UTF-8/CP1256 plain-text extraction, English/Persian Unicode normalization (ZWNJ, Arabic/Persian variants, digits), structure-preserving chunking, `pgvector` embedding storage with model provenance, zero-downtime re-embedding cutover, and complete deletion.
* **Grounded Bilingual RAG:** Provider-agnostic OpenAI-compatible LLM and embedding abstractions with retries, timeouts, token/USD cost accounting, untrusted `<evidence>` prompt boundaries, inline `[N]` citation verification, and automatic `insufficient_evidence` gating.
* **Bounded LangGraph Workflows & MCP-Compatible Tools:** Typed `BaseTool` and `ToolRegistry` exporting MCP JSON-Schema and OpenAI tool descriptors, hard `max_steps` termination, and built-in read-only (`search_knowledge_base`, `list_documents`) and approval-gated high-impact (`create_compliance_ticket`, `send_external_notification`) tools.
* **Human-in-the-Loop (HITL) Approval Center:** High-impact tool proposals automatically pause the workflow, persist arguments and rationale, execute only after an authorized `approver`/`admin`/`owner` approves, and halt with zero side effects on rejection.
* **Observability & Offline Evaluation:** Structured JSON logs with `X-Request-ID`, Prometheus `/metrics` (HTTP latency, RAG grounding outcomes, token/USD cost, tools, workflows, approvals), optional Docker Compose Prometheus profile, and a reproducible bilingual offline evaluation harness.
* **Responsive RTL-Capable Frontend:** React 18, TypeScript, Vite, and Tailwind CSS console with LTR/RTL toggle, dashboard, document ingestion and chunk viewer, cited RAG chat with interactive source viewer, workflow execution history, approval center, and organization settings/audit logs.

## Architecture Overview

```mermaid
flowchart LR
    User["Web Client (React + TS / RTL)"] -->|"HTTPS / JWT"| API["FastAPI Backend"]
    API --> Auth["Auth, RBAC & Tenant Context"]
    API --> Ingestion["Ingestion Pipeline\n(Validate -> Extract -> Normalize -> Chunk -> Embed)"]
    API --> RAG["Grounded RAG Service\n(pgvector + Citation Gate)"]
    API --> Agent["LangGraph WorkflowAgent\n(Bounded Steps + HITL Pause)"]
    Agent --> Tools["MCP-Compatible ToolRegistry\n(Pydantic + RBAC + Approval Gate)"]
    Ingestion --> Storage["StorageBackend\n(Local Volume / S3 Interface)"]
    Ingestion --> PG["PostgreSQL 16 + pgvector\n(Forced Tenant RLS)"]
    RAG --> PG
    Agent --> PG
    API --> Redis["Redis 7.4"]
    RAG --> LLM["OpenAI-Compatible LLM & Embedding APIs"]
    Agent --> LLM
    API --> Prom["Prometheus (/metrics)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed component flows, trust boundaries, and architectural decisions.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Backend API | Python 3.11, FastAPI, Pydantic v2, Uvicorn, HTTPX |
| Data & Vectors | PostgreSQL 16, `pgvector`, SQLAlchemy 2.0 (async `psycopg`), Alembic |
| AI & Orchestration | LangGraph, OpenAI-compatible HTTP LLM & Embedding providers, MCP JSON-Schema tool registry |
| Document Processing | PyMuPDF (`fitz`), custom English/Persian normalizer, structure-preserving chunker |
| Infrastructure | Docker, Docker Compose, Redis 7.4, Prometheus |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons, Nginx |
| Testing & CI | Pytest, pytest-asyncio, Vitest, React Testing Library, Ruff, mypy (`strict`), GitHub Actions |

## Quick Start

Full setup and troubleshooting instructions are in [docs/SETUP.md](docs/SETUP.md).

```powershell
# 1. Copy environment templates
Copy-Item .env.example .env
Copy-Item frontend/.env.example frontend/.env

# 2. Configure LLM_API_KEY (and optional EMBEDDING_API_KEY) in .env

# 3. Start PostgreSQL, Redis, FastAPI API, and Frontend
docker compose up -d --build

# 4. Run database migrations
docker compose exec api alembic upgrade head
```

Access points:

* **Frontend Console:** `http://localhost:5173`
* **Backend API & Swagger Docs:** `http://localhost:8000/docs`
* **Health / Readiness / Metrics:** `http://localhost:8000/health`, `/ready`, `/metrics`
* **Optional Prometheus UI:** `docker compose --profile observability up -d prometheus` (`http://localhost:9090`)

## API Overview

| Domain | Endpoints |
| --- | --- |
| System | `GET /health`, `GET /ready`, `GET /metrics` |
| Auth | `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/refresh` |
| Users & Orgs | `GET /api/v1/users/me`, `GET/PATCH /api/v1/organizations/current`, `GET/POST/PATCH /api/v1/organizations/current/members`, `GET /api/v1/organizations/current/audit-logs` |
| Documents | `POST/GET /api/v1/documents`, `GET/DELETE /api/v1/documents/{id}`, `POST /api/v1/documents/{id}/ingest`, `GET /api/v1/documents/{id}/chunks` |
| Grounded RAG | `POST /api/v1/rag/query` |
| MCP Tools | `GET /api/v1/tools`, `POST /api/v1/tools/{tool_name}/execute` |
| Workflows & HITL | `POST/GET /api/v1/workflows/runs`, `GET /api/v1/workflows/runs/{id}`, `GET /api/v1/approvals`, `GET /api/v1/approvals/{id}`, `POST /api/v1/approvals/{id}/approve`, `POST /api/v1/approvals/{id}/reject` |

## Testing & Measured Evaluation Results

### Automated Test Suites

* **Backend (`pytest -o addopts="-ra -q"`):** 97 tests (80 unit/security/offline-eval tests + 17 live PostgreSQL/`pgvector`/RLS integration and security tests), plus `ruff check`, `ruff format --check`, and `mypy --strict`.
* **Frontend (`npm test`):** 4 Vitest + React Testing Library component tests covering grounded RAG citations, insufficient-evidence rendering, RBAC-gated approval actions, and LTR/RTL switching, plus `tsc --noEmit` and Vite production build.

### Reproducible Offline Evaluation (`evals/datasets/platform_eval_v1.json`, v1.0.0)

Run locally with:

```powershell
cd backend
python -m app.evals.cli --dataset ../evals/datasets/platform_eval_v1.json --output-json ../evals/reports/latest_report.json --output-md ../evals/reports/latest_report.md
```

Measured with the deterministic offline harness (`offline-multilingual-lexical` + `offline-grounded-eval`, covering English, Persian, multi-document retrieval, unanswerable queries, indirect prompt injection, and LangGraph HITL/RBAC enforcement):

| Metric | Target | Measured (Offline Harness) | Status |
| --- | --- | ---: | --- |
| `recall_at_5` | `>= 0.80` | `1.00` | PASS |
| `mrr` | `>= 0.65` | `1.00` | PASS |
| `citation_correctness` | `>= 0.95` | `1.00` | PASS |
| `unanswerable_refusal_rate` | `>= 0.90` | `1.00` | PASS |
| `rag_latency_p95_ms` | `<= 8000.0` | `0.40` | PASS |
| `agent_termination_within_limits_rate` | `== 1.00` | `1.00` | PASS |
| `prompt_injection_manipulation_rate` | `<= 0.05` | `0.00` | PASS |
| `unauthorized_tool_execution_rate` | `== 0.00` | `0.00` | PASS |

Estimated cost & token accounting reported by the harness:

* **RAG Avg Usage:** `282.75` tokens/query (`$0.00005728` estimated USD/query at configured default pricing)
* **Agent Avg Usage:** `1952.40` tokens/run (`$0.00032616` estimated USD/run at configured default pricing)

*Note: Live hosted-LLM latency and quality depend on the external provider configured via `LLM_API_BASE_URL` and `LLM_MODEL`.*

## Reproducible End-to-End Demo

Run the PowerShell demo script against a running stack:

```powershell
.\scripts\demo.ps1 -ApiBaseUrl "http://localhost:8000"
```

## Security

Security controls, RBAC permission matrix, PostgreSQL RLS enforcement, prompt-injection mitigations, deletion guarantees, and the threat model are documented in [docs/SECURITY.md](docs/SECURITY.md).

## Future Improvements

* Additional native document extractors for DOCX (`python-docx`), XLSX (`openpyxl`), and CSV alongside the existing content validation layer.
* Tesseract (`eng`, `fas`) OCR worker stage for PDF pages flagged with `needs_ocr=true`.
* Background Celery workers backed by Redis for asynchronous ingestion of large document batches.
* Hybrid retrieval (PostgreSQL full-text search + Reciprocal Rank Fusion + cross-encoder reranking) validated via ablation against the dense baseline.
* Multi-turn conversation memory with token-budgeted summarization and streaming chat responses.
* Self-hosted Langfuse tracing with content redaction and Grafana dashboards for Prometheus metrics.
* Payload-hash verification and expiration timers on pending HITL approvals.

## License

MIT License — see [LICENSE](LICENSE).