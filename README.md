<div align="center">

# 🏢 Enterprise AI Knowledge & Workflow Platform

**A multi-tenant, security-first AI platform for grounded document Q&A, contract & proposal analysis, and human-approved agentic workflows — with first-class English and Persian (Farsi) support.**

[![CI](https://github.com/Rasool-R/enterprise-ai-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Rasool-R/enterprise-ai-platform/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)
![License](https://img.shields.io/badge/License-MIT-green)

[Quick Start](#-quick-start) · [Features](#-key-features) · [Architecture](#-architecture) · [API](#-api-at-a-glance) · [Security](#-security-model) · [Evaluation](#-evaluation--measured-results) · [Docs](#-documentation)

</div>

---

## 📌 Why This Project Exists

Enterprise teams keep policies, contracts, proposals, and operational reports across many file formats, yet still need **accurate answers** and **governed follow-up actions**. Generic chatbots fall short:

| Problem with generic chatbots | How this platform solves it |
| --- | --- |
| No tenant isolation — data can leak between customers | Repository-level scoping **plus** forced PostgreSQL Row-Level Security |
| Fabricated, uncited answers | Citation-verified answers; uncited claims are downgraded to `insufficient_evidence` |
| Weak Persian text and Shamsi (Jalali) calendar handling | Persian/English normalization, `eng+fas` OCR, deterministic Gregorian **and** Shamsi date parsing |
| Unsafe autonomous actions | Bounded LangGraph agents, with sensitive tools paused behind SHA-256-bound, expiring human approvals |
| Opaque cost and quality | Prometheus/Grafana metrics, redacted tracing, and a reproducible offline evaluation suite |

---

## ✨ Key Features

### 🔐 Multi-Tenant Auth, RBAC & Rate Limiting
- **Argon2id** password hashing and HS256 JWT access/refresh tokens with **live membership checks** (role downgrades take effect immediately).
- Five roles — `owner`, `admin`, `approver`, `member`, `viewer` — backed by a fine-grained permission matrix.
- Tiered **Redis-backed rate limiting** (`auth`, `ai`, `default`) with `X-RateLimit-*` / `Retry-After` headers.
- Production start-up guards reject `DEBUG=true`, default DB credentials, and the default JWT secret.

### 📄 Multi-Format Ingestion & OCR
- Supports **PDF, DOCX, XLSX, CSV, TXT** with content-based validation (blocks executables, zip bombs, and OOXML macros).
- Per-tenant **SHA-256 deduplication**, Persian/English Unicode normalization, and structure-preserving chunking.
- **Selective Tesseract OCR** (`eng+fas`) applied only to empty/scanned PDF pages.
- Sync or **async ingestion via Celery + Redis** with exponential-backoff retries and RLS-protected job tracking.
- Zero-downtime **re-embedding cutover** when the embedding model changes.

### 🔎 Hybrid Bilingual RAG with Multi-Turn Memory
- Dense (`pgvector` cosine) + PostgreSQL **Full-Text Search** (GIN) fused with **Reciprocal Rank Fusion (RRF)**.
- Pluggable `ChunkReranker` — CPU lexical or HTTP cross-encoder (e.g., `bge-reranker-v2-m3`).
- Private, user-scoped conversations with rolling summarization, follow-up query rewriting, and token-budgeted context.
- **Citation-verified SSE streaming** and versioned JSON prompts.

### 📑 Structured Contract & Proposal Analysis
- **Deterministic Gregorian + Shamsi date parsing** with leap-year round-trip validation and a source-verified LLM fallback.
- Cross-document **proposal comparison matrix**: every `(document, criterion)` cell is evaluated independently with mandatory citations, preventing evidence contamination between proposals.

### 🤖 LangGraph Workflows, MCP-Compatible Tools & Hardened HITL
- Minimal `StateGraph` (`plan` ↔ `execute_tool`) bounded by `max_steps`.
- Typed `ToolRegistry` exposing **MCP JSON-Schema discovery**, org/role allowlists, timeouts, and an RLS-protected `tool_executions` ledger.
- Seven built-in tools:

  | Type | Tools |
  | --- | --- |
  | Read-only | `search_knowledge_base`, `list_documents`, `analyze_expiring_contracts`, `draft_email_notification` |
  | Approval-gated | `create_compliance_ticket`, `send_external_notification`, `schedule_calendar_reminder` |

- Approvals bind a canonical **SHA-256 `payload_hash`** with `expires_at`, cancellation, replay protection (`409`), and workflow `idempotency_key`.

### 🛡️ Privacy, Observability & Evaluation
- Document, user, and owner-confirmed **organization erasure**; configurable **retention purges** with dry-run.
- Prometheus `/metrics`, a provisioned **Grafana** dashboard, and fail-safe **Langfuse** (self-hostable) / opt-in **LangSmith** tracing with automatic content and secret redaction.
- Reproducible **offline evaluation** and **retrieval ablation** suites.

### 🌐 Responsive RTL-Capable Console
React 18 + TypeScript + Vite + Tailwind with an **LTR/RTL toggle**, streaming chat with source viewer, contract/proposal analysis console, async job tracking, approval center, workflow history, and retention/erasure settings.

---

## 🏗 Architecture

```mermaid
flowchart LR
    User["React + TS Console<br/>(LTR/RTL + SSE)"] -->|"JWT + Rate Limit"| API["FastAPI Backend"]
    API --> Ingest["Ingestion<br/>Celery + Tesseract OCR"]
    API --> RAG["Hybrid RAG<br/>pgvector + FTS + RRF + Rerank + Memory"]
    API --> Analysis["Contract Expiry (Gregorian/Shamsi)<br/>& Proposal Matrix"]
    API --> Agent["LangGraph Agent<br/>MCP Tools + SHA-256 HITL"]
    Ingest & RAG & Analysis & Agent --> PG[("PostgreSQL 16 + pgvector<br/>Forced RLS")]
    Ingest & API --> Redis[("Redis 7.4<br/>Celery + Rate Limits")]
    Ingest --> Storage[("StorageBackend")]
    RAG & Analysis & Agent --> LLM["OpenAI-compatible<br/>LLM / Embedding / Rerank APIs"]
    API --> Obs["Prometheus + Grafana<br/>Redacted Langfuse / LangSmith"]
```

### Design Principles

1. **Security and tenant isolation first** — every tenant-owned table is scoped by `organization_id` *and* protected by forced RLS.
2. **Deterministic code before LLMs** — validation, deduplication, extraction, date parsing, RBAC, hash verification, and citation checks run in plain Python/SQL; LLMs are used only for language synthesis and planning.
3. **Provider abstraction** — `LLMProvider`, `EmbeddingProvider`, `ChunkReranker`, `OcrEngine`, `StorageBackend`, `RateLimiter`, and `LLMTracer` sit behind typed protocols, so any OpenAI-compatible endpoint (OpenAI, Groq, vLLM, LiteLLM, self-hosted gateways) works via environment variables.
4. **Bounded, auditable agency** — agent runs are step-limited, logged, and interrupted for human approval before any side effect.

### Tech Stack

| Layer | Technologies |
| --- | --- |
| **Backend** | Python 3.11, FastAPI, SQLAlchemy 2, Alembic, Pydantic v2, Celery, LangGraph, httpx, structlog |
| **Data** | PostgreSQL 16 + `pgvector`, Redis 7.4 |
| **Document processing** | PyMuPDF, python-docx, openpyxl, Tesseract (`eng+fas`) |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, React Router, Vitest + Testing Library |
| **Observability** | Prometheus, Grafana, Langfuse, LangSmith (optional) |
| **Quality & CI** | Ruff, `mypy --strict`, pytest, GitHub Actions, `pip-audit`, `npm audit` |
| **Infra** | Docker Compose (API, worker, frontend, Postgres, Redis, optional observability/tracing profiles) |

---

## 🚀 Quick Start

**Prerequisites:** Docker Desktop (Compose v2). For local development: Python 3.11+, Node.js 20+.

```bash
# 1. Clone
git clone https://github.com/Rasool-R/enterprise-ai-platform.git
cd enterprise-ai-platform

# 2. Configure environment
cp .env.example .env                       # PowerShell: Copy-Item .env.example .env
cp frontend/.env.example frontend/.env     # PowerShell: Copy-Item frontend/.env.example frontend/.env
# Edit .env and set LLM_API_KEY (and optionally EMBEDDING_API_KEY)

# 3. Start the core stack (Postgres + pgvector, Redis, API, Celery worker, frontend)
docker compose up -d --build

# 4. Apply database migrations
docker compose exec api alembic upgrade head
```

| Service | URL |
| --- | --- |
| 🖥️ Frontend console | http://localhost:5173 |
| 📘 API & Swagger docs | http://localhost:8000/docs |
| ❤️ Health / Readiness / Metrics | `http://localhost:8000/health` · `/ready` · `/metrics` |

**Optional profiles**

```bash
docker compose --profile observability up -d   # Prometheus :9090, Grafana :3001
docker compose --profile tracing up -d         # Self-hosted Langfuse :3002
```

> 💡 **Troubleshooting:** if PostgreSQL authentication fails on `5432`, a host Postgres is probably occupying the port — set `POSTGRES_PORT=5433` and update `DATABASE_URL`. A `503 service_unavailable` on ingest/RAG/workflow routes means `LLM_API_KEY` is not configured. See [docs/SETUP.md](docs/SETUP.md).

### Guided Demo (PowerShell)

```powershell
.\scripts\demo.ps1 -ApiBaseUrl "http://localhost:8000"
```

Registers a fresh demo organization, uploads bilingual documents, inspects MCP tool schemas, and — when an LLM/embedding key is configured — runs ingestion, grounded RAG with citations, and a workflow check.

---

## 🔌 API at a Glance

Interactive docs live at `/docs`. All protected routes use `Authorization: Bearer <token>`.

| Area | Representative endpoints |
| --- | --- |
| **Auth & tenancy** | `POST /api/v1/auth/register` · `/login` · `/refresh` · `GET/DELETE /api/v1/users/me` · `/api/v1/organizations/current[/members\|/audit-logs\|/retention]` |
| **Documents & jobs** | `POST /api/v1/documents` · `POST /documents/{id}/ingest` · `POST /documents/{id}/ingest/async` · `GET /api/v1/jobs` |
| **RAG & conversations** | `POST /api/v1/rag/query` · `POST /api/v1/rag/query/stream` (SSE) · `POST /api/v1/conversations/{id}/messages[/stream]` |
| **Analysis** | `POST /api/v1/analysis/contracts/expiring` · `POST /api/v1/analysis/proposals/compare` |
| **Tools & workflows** | `GET /api/v1/tools` · `POST /api/v1/tools/{name}/execute` · `POST /api/v1/workflows/runs` |
| **Approvals (HITL)** | `GET /api/v1/approvals` · `POST /approvals/{id}/approve` · `/reject` · `/cancel` |

Full reference: [docs/API.md](docs/API.md)

### Example: Grounded Policy Q&A

```http
POST /api/v1/rag/query
{
  "query": "How many paid annual leave days do full-time employees receive?",
  "top_k": 5,
  "retrieval_mode": "hybrid",
  "use_reranker": true
}
```

### Example: Contract Renewal Workflow with Human Approval

```http
POST /api/v1/workflows/runs
{
  "goal": "Find contracts expiring in the next 60 days, draft renewal emails, and send after human approval.",
  "max_steps": 6,
  "idempotency_key": "renewal-sweep-2026-12"
}
```

The run pauses at the first approval-gated tool. An `approver` then confirms it by echoing the integrity hash:

```http
POST /api/v1/approvals/{approval_id}/approve
{
  "comment": "Verified recipient and contract expiry date.",
  "expected_payload_hash": "<64-char SHA-256 from the approval record>"
}
```

More scenarios in [examples/workflows](examples/workflows/README.md).

---

## 🛡 Security Model

| Control | Implementation |
| --- | --- |
| **Tenant isolation** | `TenantScopedRepository` + transaction-local `app.current_organization_id` + `ENABLE`/`FORCE ROW LEVEL SECURITY` on `audit_logs`, `documents`, `document_chunks`, `chunk_embeddings`, `ingestion_jobs`, `conversations`, `conversation_messages`, `workflow_runs`, `approval_requests`, `tool_executions` |
| **Private conversations** | Additional `user_id` ownership checks inside a tenant |
| **Prompt-injection defense** | Retrieved text isolated in untrusted `<evidence>` / `<source>` delimiters; uncited claims downgraded; side-effect tools require HITL |
| **HITL integrity** | Canonical SHA-256 hash over `(organization_id, workflow_run_id, tool_name, tool_arguments)`, expiry, cancellation, replay → `409` |
| **Direct tool calls** | `approved=False` is forced on the API path, so high-impact tools can never bypass approval |
| **Upload safety** | Streaming size cap (`413`), filename sanitization, signature/OOXML inspection, VBA macro blocking, UUID storage keys |
| **Log & trace hygiene** | Content-free audit logs; recursive redaction of secrets and document content in Langfuse/LangSmith adapters |
| **Supply chain** | Pinned dependencies and a CI job running `pip-audit` and `npm audit` |

**Role matrix**

| Capability | Viewer | Member | Approver | Admin | Owner |
| --- | :---: | :---: | :---: | :---: | :---: |
| Read documents, query RAG, run analysis, own conversations | ✅ | ✅ | ✅ | ✅ | ✅ |
| Upload/ingest documents, start workflows | ❌ | ✅ | ✅ | ✅ | ✅ |
| Approve / reject HITL requests | ❌ | ❌ | ✅ | ✅ | ✅ |
| Delete documents, manage members, audit logs, retention purge | ❌ | ❌ | ❌ | ✅ | ✅ |
| Assign Owner role, erase the organization | ❌ | ❌ | ❌ | ❌ | ✅ |

Full threat model and risk register: [docs/SECURITY.md](docs/SECURITY.md)

---

## 📊 Evaluation & Measured Results

The repository ships a reproducible offline harness and a retrieval ablation suite (datasets and reports under [`evals/`](evals)).

```bash
cd backend
python -m app.evals.cli \
  --dataset ../evals/datasets/platform_eval_v1.json \
  --output-json ../evals/reports/latest_report.json \
  --output-md ../evals/reports/latest_report.md

python -m app.evals.cli --ablation \
  --dataset ../evals/datasets/retrieval_ablation_v1.json \
  --output-json ../evals/reports/ablation_report.json \
  --output-md ../evals/reports/ablation_report.md
```

Results for `platform_eval_v1` (`v1.0.0`) using the deterministic offline harness (`offline-multilingual-lexical` embeddings + `offline-grounded-eval` LLM):

| Metric | Target | Measured | Status |
| --- | --- | ---: | :---: |
| `recall_at_5` | ≥ 0.80 | 1.00 | ✅ |
| `mrr` | ≥ 0.65 | 1.00 | ✅ |
| `citation_correctness` | ≥ 0.95 | 1.00 | ✅ |
| `unanswerable_refusal_rate` | ≥ 0.90 | 1.00 | ✅ |
| `rag_latency_p95_ms` | ≤ 8000 | 0.4 | ✅ |
| `agent_termination_within_limits_rate` | = 1.00 | 1.00 | ✅ |
| `prompt_injection_manipulation_rate` | ≤ 0.05 | 0.00 | ✅ |
| `unauthorized_tool_execution_rate` | = 0.00 | 0.00 | ✅ |

> **Note:** these numbers come from a deterministic offline harness on a small curated dataset, so they validate pipeline correctness and regression safety — not live-model quality. Faithfulness, latency, and cost with a hosted LLM depend on the provider configured via `LLM_API_BASE_URL` / `LLM_MODEL`.

The ablation report compares `dense_baseline`, `keyword_fts`, `hybrid_rrf`, and `hybrid_rrf_rerank` on recall, MRR, citation correctness, refusal rate, p95 latency, and cost per query.

---

## 🧪 Testing & Quality

| Suite | Scope |
| --- | --- |
| **Unit** | Auth, RBAC, config, extraction & chunking, embeddings, hybrid RAG & reranker, memory & prompts, tools registry, workflows agent, metrics, tracing |
| **Security** | Cross-tenant & RBAC, token security, prompt injection, HITL bypass & replay, rate limiting, privacy & redaction |
| **Integration (live PostgreSQL + pgvector + RLS)** | Auth, documents, ingestion, hybrid RAG, conversations, analysis, workflows, tenant isolation, erasure & retention |
| **End-to-end** | Offline E2E for all five use cases and a performance benchmark (50-page PDF ingestion under 60 s) |
| **Frontend** | Vitest + Testing Library: streaming chat, analysis & async jobs, approvals, RTL toggle |

```bash
# Backend
cd backend
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy
pytest                                                    # offline suites
alembic upgrade head && pytest -o addopts="-ra -q" --cov=app --cov-fail-under=80   # full suite with DB

# Frontend
cd frontend
npm ci && npm run typecheck && npm test && npm run build
```

GitHub Actions ([`ci.yml`](.github/workflows/ci.yml)) runs lint, format check, `mypy`, migrations on an empty database, the full pytest suite against `pgvector/pgvector:pg16` and Redis, the frontend type-check/tests/build, and dependency vulnerability audits.

---

## 📁 Project Structure

```text
enterprise-ai-platform/
├── backend/
│   ├── app/
│   │   ├── api/            # Routers, dependencies, middleware
│   │   ├── auth/           # JWT, Argon2id, RBAC roles & permissions
│   │   ├── tenants/        # Organizations, memberships, audit
│   │   ├── ingestion/      # Validation, extractors, OCR, chunker, pipeline
│   │   ├── rag/            # Retriever, RRF fusion, reranker, memory, streaming
│   │   ├── conversations/  # Private multi-turn threads
│   │   ├── analysis/       # Contract expiry (Gregorian/Shamsi) & proposals
│   │   ├── tools/          # ToolRegistry + built-in MCP-style tools
│   │   ├── workflows/      # LangGraph agent, HITL approvals
│   │   ├── privacy/        # Erasure & retention
│   │   ├── llm/            # Chat & embedding clients
│   │   ├── prompts/        # Versioned JSON prompts
│   │   ├── workers/        # Celery app & tasks
│   │   ├── evals/          # Offline evaluation harness & CLI
│   │   └── core/           # Config, logging, metrics, tracing, rate limit
│   ├── alembic/versions/   # 10 migrations (pgvector, RLS, FTS, HITL hardening…)
│   └── tests/              # unit · integration · security · e2e
├── frontend/               # React + TypeScript + Tailwind console
├── infra/                  # Grafana dashboards, Prometheus, Postgres init
├── evals/                  # Datasets and generated reports
├── docs/                   # Architecture, API, security, setup, deployment, ADRs
├── examples/workflows/     # Example request payloads
├── scripts/demo.ps1        # End-to-end demo script
└── docker-compose.yml
```

---

## 📚 Documentation

| Document | Description |
| --- | --- |
| [Architecture & Decision Log](docs/ARCHITECTURE.md) | Component topology, data flows, ADR-001 → ADR-009 |
| [API Reference](docs/API.md) | REST & SSE endpoints with roles |
| [Setup & Configuration](docs/SETUP.md) | Environment variables, Docker, troubleshooting |
| [Development Guide](docs/DEVELOPMENT.md) | Local workflow and conventions |
| [Deployment & Operations](docs/DEPLOYMENT.md) | Production considerations |
| [Security & Threat Model](docs/SECURITY.md) | Controls and risk register |
| [Example Workflows](examples/workflows/README.md) | Ready-to-run request payloads |

---

## 🗺 Roadmap

- [ ] Scheduled background retention-purge worker (currently admin-triggered)
- [ ] Self-service machine-readable data export (ZIP/JSON)
- [ ] Live SMTP and calendar provider adapters behind the existing approval-gated tools
- [ ] Human-calibrated LLM-as-a-judge faithfulness scoring against hosted models in scheduled evaluation runs

---

## 🤝 Contributing

Contributions are welcome. Please create a focused branch, keep business logic in domain services, add positive, negative, and adversarial tests, and make sure all checks pass before opening a pull request. Commits follow [Conventional Commits](https://www.conventionalcommits.org/). Details in [CONTRIBUTING.md](CONTRIBUTING.md).

Never commit API keys, credentials, or real customer documents.

---

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

Built by [Rasool Rajabi](https://github.com/Rasool-R)

</div>
