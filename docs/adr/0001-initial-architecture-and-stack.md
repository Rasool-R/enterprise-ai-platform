# ADR 0001: Initial Platform Architecture and Technology Stack

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

The platform must serve multi-tenant enterprise knowledge retrieval and operational workflow execution across English and Persian documents under strict constraints: no GPU assumption, low operational budget, strict tenant isolation, verifiable citations, defense against indirect prompt injection, and full local reproducibility via Docker Compose.

## Decisions

### 1. Backend & Data Store
- **Choice:** Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2 (async), Alembic, PostgreSQL 16 with `pgvector` and full-text search, Redis + Celery.
- **Rationale:** Keeping relational entities, tenant scopes, audit logs, full-text indexes, vector embeddings, and workflow checkpoints inside PostgreSQL ensures transactional consistency (especially for complete data deletion) and avoids operational overhead from managing a separate vector database.
- **Alternatives Rejected:** Dedicated vector databases (e.g., Qdrant/Pinecone) add synchronization complexity for tenant filtering and deletion without demonstrated scale need.

### 2. AI Orchestration & LangChain Boundary
- **Choice:** LangGraph for stateful workflow orchestration (typed state, persistent checkpoints, interrupts, hard step and time limits). Custom, pure-Python interfaces for LLM providers, embeddings, pgvector retrieval, reciprocal rank fusion (RRF), reranking, and prompt versioning.
- **Rationale:** Deterministic retrieval, security filtering, and evaluation logic must remain fully transparent, unit-testable, and free from hidden framework abstractions. LangChain is restricted strictly to thin message/model or tool wrappers where it adds clear value.
- **Alternatives Rejected:** Autonomous multi-agent frameworks (e.g., CrewAI, AutoGen) introduce unpredictable execution loops, weak authorization boundaries, and difficult debugging.

### 3. Document Processing & Persian Support
- **Choice:** PyMuPDF (`fitz`), `python-docx`, `openpyxl`, standard CSV parsing, content-based file type detection, and conditional Tesseract OCR (`eng`, `fas`) invoked only on pages lacking extractable text.
- **Rationale:** Meets CPU-only ingestion latency constraints while supporting English and Persian Unicode normalization (Arabic/Persian character unification, ZWNJ handling, digit normalization).
- **Alternatives Rejected:** GPU-dependent document layout parsers conflict with the CPU-only deployment constraint.

### 4. Tool Execution & Human-in-the-Loop (HITL)
- **Choice:** Model Context Protocol (MCP) behind an application-level security gateway enforcing schema validation, per-role/per-organization allowlists, and authorization checks before every execution. Sensitive external actions pause execution and require explicit approval verified against payload hash, expiry, requester, and state.
- **Rationale:** The LLM is never trusted as a security boundary; retrieved document content and external outputs are treated strictly as untrusted data.

### 5. Frontend
- **Choice:** React, TypeScript, Tailwind CSS, and accessible component primitives with full RTL layout support.
- **Rationale:** Clean separation from the FastAPI backend with strong support for bidirectional (EN/FA) text rendering, citation inspection, and approval workflows.

### 6. Observability & Privacy
- **Choice:** Structured JSON logging with request correlation IDs, Prometheus + Grafana for operational metrics, and self-hosted Langfuse as the default LLM tracer. An optional LangSmith adapter remains disabled by default and redacts document contents if enabled.
- **Rationale:** Self-hosted tracing preserves organizational data privacy while enabling per-query token accounting, cost reporting, and prompt version tracking.

### 7. Default Provider Configuration
- **Choice:** OpenAI-compatible HTTP client configured via environment variables (`LLM_API_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`) and multilingual embeddings behind an `EmbeddingProvider` interface recording model name, version, and dimension.
- **Rationale:** Enables low-cost hosted execution initially while allowing seamless migration to alternative hosted or local models (e.g., `bge-m3`) without altering domain logic.

## Consequences

- All retrieval optimizations (hybrid search, reranking, query rewriting, context compression) must be validated via ablation benchmarks before retention.
- Multi-agent decomposition is forbidden unless measured failures in the minimal workflow graph justify a dedicated agent.
- Embedding schema design must carry model metadata from inception to support zero-downtime re-embedding.

## Initial Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Degraded Persian retrieval quality | High | High | Dedicated Persian Unicode normalizer, multilingual embeddings, Persian ground-truth evaluation samples |
| LLM token cost overruns | Medium | High | Per-request token budgets, deterministic logic before LLM calls, per-query cost reporting |
| Prompt-injection bypass | Medium | Critical | Strict data/instruction separation, application-enforced MCP allowlists, HITL payload hash verification |
| Complex PDF ingestion failures | High | Medium | Stage-isolated idempotent pipeline with per-stage error recording and graceful partial-failure handling |
| Poor Persian OCR accuracy | High | Medium | Conditional OCR only on image-only pages, image preprocessing, OCR provenance metadata |
| Embedding model migration | Medium | Medium | Store embedding model name, version, and dimension; support parallel re-embedding without read downtime |
| Unreliable LLM-as-a-judge scores | Medium | Medium | Deterministic retrieval/citation metrics combined with human-labeled calibration subset |