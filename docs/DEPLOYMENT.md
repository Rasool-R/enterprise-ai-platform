# Deployment & Operations Guide

## Production Hardening Checklist

Before starting with `ENVIRONMENT=production`, verify:

1. `DEBUG=false` (enforced by startup validation).
2. `JWT_SECRET_KEY` is a random high-entropy secret of at least 32 characters (default placeholder is rejected in production).
3. `DATABASE_URL` uses non-default credentials and connects as a least-privilege PostgreSQL role (`NOSUPERUSER NOBYPASSRLS`) so forced PostgreSQL RLS applies at the database layer.
4. `RATE_LIMIT_ENABLED=true` and `RATE_LIMIT_BACKEND=redis` are active.
5. `CORS_ORIGINS` is restricted to your exact frontend origins.
6. Secrets (`JWT_SECRET_KEY`, `LLM_API_KEY`, `EMBEDDING_API_KEY`, `LANGFUSE_SECRET_KEY`) are injected via environment variables or a secret manager, never committed to Git.

## Container Topology & Resource Limits

`docker-compose.yml` configures explicit memory caps across services:

* `postgres` (`pgvector/pgvector:pg16`): `512m`
* `redis` (`redis:7.4-alpine` with AOF persistence): `256m`
* `api` (FastAPI + Uvicorn + Tesseract `eng`/`fas`): `512m`
* `worker` (Celery worker sharing `document_storage` volume): `512m`
* `frontend` (Multi-stage Vite build served by Nginx): `128m`
* Optional profile `observability`: `prometheus` (`256m`) + `grafana` (`256m`)
* Optional profile `tracing`: `langfuse-db` (`256m`) + `langfuse` (`512m`)

Start core stack plus observability:

```powershell
docker compose --profile observability up -d --build
docker compose exec api alembic upgrade head
```

Start optional self-hosted Langfuse tracing:

```powershell
docker compose --profile tracing up -d
```

## Backup & Restore

### PostgreSQL Backup

```powershell
docker compose exec -T postgres pg_dump -U app_user -d enterprise_ai -Fc > backup_enterprise_ai.dump
```

### PostgreSQL Restore

```powershell
Get-Content -Raw -Encoding Byte backup_enterprise_ai.dump | docker compose exec -T postgres pg_restore -U app_user -d enterprise_ai --clean --if-exists
```

### Binary Document Volume Backup

Back up the `document_storage` Docker volume (or configure an S3-compatible `StorageBackend` with bucket versioning in cloud deployments) alongside PostgreSQL dumps to keep raw files and metadata consistent.

## Health & Monitoring

* Liveness: `GET /health`
* Readiness: `GET /ready` (verifies PostgreSQL `pgvector` extension and Redis ping)
* Metrics: `GET /metrics` scraped by Prometheus and visualized in Grafana (`Enterprise AI Knowledge & Workflow Platform` dashboard).