# Setup & Operations Guide

## Prerequisites

* **Docker Desktop** (with Docker Compose v2)
* **Python 3.11+** (for local linting, type-checking, tests, and evaluation CLI)
* **Node.js 20+** and **npm** (for local frontend development and Vitest tests)
* **Git**

## 1. Environment Configuration

Copy the example environment files from the repository root:

```powershell
Copy-Item .env.example .env
Copy-Item frontend/.env.example frontend/.env
```

Key environment variables in `.env`:

| Variable | Description | Default |
| --- | --- | --- |
| `JWT_SECRET_KEY` | Signing secret for HS256 JWTs (min 32 chars; must change in production) | Dev-only placeholder |
| `POSTGRES_PORT` | Host port mapped to PostgreSQL (change to `5433` if local Postgres occupies `5432`) | `5432` |
| `DATABASE_URL` | PostgreSQL connection URL for local CLI tools (`alembic`, `pytest`) | `postgresql+psycopg://...@localhost:5432/enterprise_ai` |
| `LLM_API_BASE_URL` | OpenAI-compatible base URL for chat completions | `https://api.openai.com/v1` |
| `LLM_API_KEY` | API key for LLM provider (also used as fallback for embeddings) | *(empty)* |
| `LLM_MODEL` | Chat model identifier | `gpt-4o-mini` |
| `EMBEDDING_API_BASE_URL` | Optional dedicated base URL for embeddings | *(falls back to LLM)* |
| `EMBEDDING_API_KEY` | Optional dedicated API key for embeddings | *(falls back to LLM)* |
| `EMBEDDING_MODEL` | Embedding model identifier | `text-embedding-3-small` |
| `EMBEDDING_DIMENSION` | Expected vector dimension stored in `pgvector` | `1536` |

## 2. Running the Full Stack via Docker Compose

```powershell
# Start PostgreSQL (pgvector), Redis, FastAPI API, and Nginx-served Frontend
docker compose up -d --build

# Apply Alembic database migrations
docker compose exec api alembic upgrade head

# Verify service health
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
```

Optional Prometheus monitoring stack:

```powershell
docker compose --profile observability up -d prometheus
```

To stop services while preserving database volumes:

```powershell
docker compose down
```

## 3. Local Development & Verification

### Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e "./backend[dev]"

cd backend
ruff check .
ruff format --check .
mypy

# Fast unit, security, and offline evaluation tests (no Docker required)
pytest

# Full suite including PostgreSQL, pgvector, and RLS integration tests
# (requires `docker compose up -d postgres` and `alembic upgrade head`)
alembic upgrade head
pytest -o addopts="-ra -q"
cd ..
```

### Offline Evaluation Harness

```powershell
cd backend
python -m app.evals.cli `
  --dataset ../evals/datasets/platform_eval_v1.json `
  --output-json ../evals/reports/latest_report.json `
  --output-md ../evals/reports/latest_report.md
cd ..
```

### Frontend

```powershell
cd frontend
npm ci
npm run typecheck
npm test
npm run build
npm run dev
```

## 4. Troubleshooting

* **PostgreSQL `password authentication failed` on `127.0.0.1:5432`:** A local Windows PostgreSQL service is likely listening on port `5432`. Set `POSTGRES_PORT=5433` and update `DATABASE_URL` port to `5433` in `.env`, then run `docker compose up -d postgres`.
* **`503 service_unavailable` during `/ingest`, `/rag/query`, or `/workflows/runs`:** Verify `LLM_API_KEY` (and `EMBEDDING_API_KEY` if using a separate provider) is set in `.env` and recreate the `api` container via `docker compose up -d api`.
* **Docker port conflict on `5173` or `8000`:** Override `FRONTEND_PORT` or `API_PORT` in `.env`.