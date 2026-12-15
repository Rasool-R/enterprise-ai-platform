# Development Guide

## Repository Layout

* `backend/app/api/`: FastAPI routers, auth/RBAC dependencies, and request-context middleware.
* `backend/app/auth/`: Argon2id hashing, HS256 JWT tokens, and RBAC permission mappings.
* `backend/app/core/`: Settings validation, structured logging, Prometheus metrics, rate limiting, and redacted tracing.
* `backend/app/db/`: Async SQLAlchemy engine, `TenantEntity`, `TenantScopedRepository`, and PostgreSQL RLS helpers.
* `backend/app/ingestion/`: Content-based validation, PDF/DOCX/XLSX/CSV/TXT extractors, Tesseract OCR, Persian/English normalizer, chunker, and re-embedding pipeline.
* `backend/app/workers/`: Celery app, async task bridge, exponential-backoff retry runner, and dispatcher.
* `backend/app/rag/`: `pgvector` dense retriever, PostgreSQL FTS keyword retriever, RRF fusion, rerankers, memory windowing, follow-up rewriting, and SSE streaming.
* `backend/app/conversations/`: Private user-scoped multi-turn conversation models and services.
* `backend/app/analysis/`: Deterministic Gregorian/Shamsi date engine, contract expiry analysis, and proposal comparison.
* `backend/app/tools/` & `backend/app/workflows/`: MCP-compatible `ToolRegistry`, `ToolExecution` ledger, LangGraph `WorkflowAgent`, and hardened HITL approvals.
* `backend/app/prompts/`: Immutable versioned JSON prompt definitions.
* `backend/app/privacy/`: Complete user/organization erasure and data retention purge services.
* `backend/app/evals/`: Offline bilingual evaluation and retrieval ablation harness.
* `frontend/src/`: React 18, TypeScript, Vite, Tailwind CSS console with RTL support and Vitest suites.

## Quality Checks

### Backend

```powershell
cd backend
ruff format --check .
ruff check .
mypy
pytest                                # Fast unit, security, offline E2E, and benchmark tests
pytest -o addopts="-ra -q" --cov=app  # Full suite including PostgreSQL/pgvector/RLS tests
cd ..
```

### Frontend

```powershell
cd frontend
npm run typecheck
npm test
npm run build
cd ..
```

## Database Migrations

Create and verify Alembic migrations against PostgreSQL:

```powershell
cd backend
alembic revision -m "descriptive_change"
alembic upgrade head
alembic current
cd ..
```

All new tenant-owned tables must inherit `TenantEntity` and enable forced PostgreSQL Row-Level Security using `app.db.rls.enable_tenant_rls_statements`.