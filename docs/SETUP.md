# Setup & Operations Guide

## Prerequisites

* **Docker Desktop** (with Docker Compose v2)
* **Python 3.11+** (for local linting, type-checking, tests, and evaluation CLI)
* **Node.js 20+** and **npm** (for local frontend development and Vitest tests)
* **Git**

## 1. Environment Configuration

Copy the environment templates from the repository root:

```powershell
Copy-Item .env.example .env
Copy-Item frontend/.env.example frontend/.env
```

Core variables in `.env`:

| Group | Variables | Notes |
| --- | --- | --- |
| Auth & DB | `JWT_SECRET_KEY`, `DATABASE_URL`, `POSTGRES_PORT`, `REDIS_URL` | Change `POSTGRES_PORT` to `5433` if local Postgres occupies `5432` |
| LLM & Embeddings | `LLM_API_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION` | OpenAI-compatible HTTP endpoints |
| Retrieval & Memory | `RAG_RETRIEVAL_MODE` (`hybrid`), `RAG_RERANKER_PROVIDER` (`lexical` / `http` / `none`), `RAG_MAX_CONTEXT_TOKENS`, `RAG_ENABLE_FOLLOWUP_REWRITE` | Set `RAG_RERANKER_API_BASE_URL` when using `http` cross-encoder |
| OCR & Workers | `OCR_ENABLED`, `OCR_LANGUAGES` (`eng+fas`), `CELERY_MAX_RETRIES`, `CELERY_RETRY_BACKOFF_SECONDS` | Tesseract `eng` + `fas` preinstalled in Docker image |
| HITL & Tools | `APPROVAL_DEFAULT_TTL_MINUTES`, `TOOL_DEFAULT_TIMEOUT_SECONDS`, `TOOL_ALLOWED_NAMES` | Empty `TOOL_ALLOWED_NAMES` allows all registered tools |
| Security & Retention | `RATE_LIMIT_ENABLED`, `RATE_LIMIT_BACKEND` (`redis`), `RETENTION_*_DAYS` | Tiered auth/AI/default limits |
| Observability | `GRAFANA_PORT`, `TRACING_ENABLED`, `LANGFUSE_*`, `TRACING_LANGSMITH_ENABLED` | LangSmith off by default; document redaction enforced |

## 2. Running the Stack with Docker Compose

```powershell
# Start core stack: PostgreSQL (pgvector), Redis, FastAPI API, Celery Worker, and Frontend
docker compose up -d --build

# Apply all Alembic migrations
docker compose exec api alembic upgrade head

# Verify health and readiness
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
```

Optional profiles:

```powershell
# Prometheus (http://localhost:9090) + Grafana (http://localhost:3001)
docker compose --profile observability up -d

# Self-hosted Langfuse UI (http://localhost:3002)
docker compose --profile tracing up -d
```

## 3. Local Development & Testing

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e "./backend[dev]"

# Backend checks (offline unit, security, E2E, and performance benchmarks)
cd backend
ruff check .
ruff format --check .
mypy
pytest

# Full backend suite with PostgreSQL + pgvector + RLS + coverage
alembic upgrade head
pytest -o addopts="-ra -q" --cov=app --cov-fail-under=80
cd ..

# Frontend checks
cd frontend
npm ci
npm run typecheck
npm test
npm run build
cd ..
```

## 4. Troubleshooting

* **PostgreSQL authentication failure on `127.0.0.1:5432`:** A host PostgreSQL service is likely bound to `5432`. Set `POSTGRES_PORT=5433` and update `DATABASE_URL` in `.env`, then restart `postgres`.
* **`503 service_unavailable` on `/ingest`, `/rag/query`, or `/workflows/runs`:** Set `LLM_API_KEY` (and optional `EMBEDDING_API_KEY`) in `.env` and recreate `api` and `worker` containers (`docker compose up -d api worker`).
* **Running Celery directly on Windows outside Docker:** Add `--pool=solo` because Windows lacks `fork`; inside Docker Compose the Linux worker runs with `--concurrency=2`.