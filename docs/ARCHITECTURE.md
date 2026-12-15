# System Architecture

## Design Priorities

1. **Security and Tenant Isolation First:** Every tenant-owned table and repository enforces `organization_id` scoping reinforced by forced PostgreSQL Row-Level Security (RLS).
2. **Deterministic Code Before LLMs:** Upload validation, deduplication, multi-format extraction, Gregorian/Shamsi date parsing, RBAC, payload-hash verification, and citation checks execute in deterministic Python/SQL; LLMs are invoked only where language synthesis or planning is required.
3. **Provider Abstraction:** Chat completion (`LLMProvider`), embeddings (`EmbeddingProvider`), reranking (`ChunkReranker`), OCR (`OcrEngine`), binary storage (`StorageBackend`), rate limiting (`RateLimiter`), and tracing (`LLMTracer`) sit behind typed protocols.
4. **Bounded, Auditable Agency:** Deterministic use cases (Policy Q&A, Contract Expiry Analysis, Proposal Comparison) run directly on the RAG and analysis services; multi-step agentic workflows use a minimal LangGraph `StateGraph` (`plan` <-> `execute_tool`) with `max_steps` bounds and mandatory HITL interrupts.

## Component Topology

```mermaid
flowchart TB
    subgraph ClientLayer["Client Layer (Untrusted)"]
        Browser["React 18 / TypeScript SPA\n(LTR & RTL + SSE Streaming)"]
    end

    subgraph ApiLayer["FastAPI Application Layer"]
        MW["Middleware Stack\n(RequestContext -> CORS -> Tiered RateLimit)"]
        Deps["Auth & RBAC Dependencies\n(JWT + Live DB Role + SET LOCAL RLS)"]
        Routes["REST & SSE Routers\n(auth, users, orgs, privacy, docs, jobs, rag, conversations, analysis, tools, workflows, approvals)"]
    end

    subgraph DomainLayer["Domain & AI Services"]
        Ingest["IngestionPipeline + Celery Worker\n(PDF/DOCX/XLSX/CSV/TXT + Tesseract OCR -> Chunker -> Embedder)"]
        RagSvc["RagService\n(pgvector Dense + PG FTS + RRF + Reranker + Memory + SSE)"]
        AnalysisSvc["DocumentAnalysisService\n(Gregorian/Shamsi Contract Parser + Proposal Matrix)"]
        WfSvc["WorkflowService + LangGraph WorkflowAgent\n(Bounded Steps + SHA-256 HITL Pause/Resume)"]
        ToolReg["ToolRegistry\n(MCP Schema + Allowlist + Timeouts + RBAC + Ledger)"]
        Privacy["PrivacyAndRetentionService & AuditService"]
    end

    subgraph DataLayer["Persistence, Queues & Observability"]
        PG[("PostgreSQL 16 + pgvector\n(Forced RLS + GIN FTS)")]
        Redis[("Redis 7.4\n(Celery Broker + Rate Limits)")]
        ObjStore[("StorageBackend\n(Local Volume / S3 Interface)")]
        ExtLLM["OpenAI-Compatible\nLLM, Embedding & Rerank APIs"]
        Obs["Prometheus + Grafana\nLangfuse / Optional LangSmith (Redacted)"]
    end

    Browser --> MW --> Deps --> Routes
    Routes --> Ingest & RagSvc & AnalysisSvc & WfSvc & ToolReg & Privacy
    Ingest --> ObjStore & PG & ExtLLM & Redis
    RagSvc --> PG & ExtLLM & Obs
    AnalysisSvc --> PG & ExtLLM
    WfSvc --> ToolReg & PG & ExtLLM & Obs
    ToolReg --> RagSvc & AnalysisSvc & PG
    Privacy --> PG & ObjStore & Redis
    MW --> Redis & Obs
```

## Core Data Flows

1. **Document Ingestion (Sync & Async Celery):** Uploads stream with early byte-size cutoff (`413`), content-based signature/OOXML macro inspection, and per-tenant SHA-256 deduplication. Extractors cover PDF (with selective `eng+fas` Tesseract OCR on empty pages), DOCX (headings/tables), XLSX (per-sheet pages with cell caps), CSV (delimiter sniffing + `cp1256`), and TXT. `POST /documents/{id}/ingest/async` dispatches idempotent Celery jobs tracked in RLS-protected `ingestion_jobs` with exponential-backoff retries on transient failures.
2. **Hybrid RAG, Multi-Turn Memory & Verified SSE Streaming:** Queries run dense `pgvector` and PostgreSQL `simple`-config GIN FTS retrieval, combine rankings via Reciprocal Rank Fusion (RRF), apply pluggable reranking (`lexical` CPU or HTTP cross-encoder), enforce per-request context token budgets, and load versioned JSON prompts (`app/prompts/*.json`). Conversations isolate history per `(organization_id, user_id)` with rolling summarization and follow-up query rewriting. SSE endpoints verify citations before emitting progressive deltas.
3. **Structured Analysis:** Contract expiry analysis parses Gregorian and Shamsi (Jalali) dates deterministically with leap-year round-trip validation and source-verified LLM fallback only when needed. Proposal comparison evaluates each `(document, criterion)` cell independently with mandatory inline citations.
4. **Hardened HITL Workflows & MCP Tools:** `ToolRegistry` enforces allowlists, strict Pydantic input validation, RBAC, timeouts, and persists `tool_executions`. High-impact tools pause LangGraph runs, store canonical SHA-256 `payload_hash` and `expires_at`, and execute only after an authorized `approver`/`admin`/`owner` passes integrity and expiry checks.

## Architectural Decision Log (ADR)

| ID | Decision | Rationale & Trade-offs |
| --- | --- | --- |
| ADR-001 | PostgreSQL 16 + `pgvector` as unified transactional and vector store | Eliminates dual-write sync drift and supports transactional tenant RLS plus cascade deletion across documents, chunks, and embeddings. |
| ADR-002 | Forced PostgreSQL RLS alongside `TenantScopedRepository` | Defense in depth across `audit_logs`, `documents`, `document_chunks`, `chunk_embeddings`, `ingestion_jobs`, `conversations`, `conversation_messages`, `workflow_runs`, `approval_requests`, and `tool_executions`. |
| ADR-003 | Minimal LangGraph `StateGraph` without LangChain retrieval chains | Keeps retrieval, citation checks, authorization, and cost accounting strictly typed (`mypy --strict`) and directly testable offline. |
| ADR-004 | Direct OpenAI-compatible HTTP clients (`httpx`) for LLM, Embeddings, and Rerankers | Vendor-neutral support for OpenAI, Groq, vLLM, LiteLLM, or self-hosted gateways via env vars with deterministic `MockTransport` tests. |
| ADR-005 | Isolated `MetricsCollector` per FastAPI app instance | Prevents global Prometheus registry collisions across test apps while exposing standard `/metrics` scraping. |
| ADR-006 | PostgreSQL `simple` GIN FTS + RRF + pluggable `ChunkReranker` | Supports bilingual English/Persian text and exact contract codes inside PostgreSQL without an external search cluster; every retrieval change is validated via ablation. |
| ADR-007 | Deterministic Gregorian/Shamsi parser and cell-isolated proposal comparison outside agent graph | Zero-cost, repeatable date validation with leap-year round-trip verification and no cross-proposal evidence contamination. |
| ADR-008 | Canonical SHA-256 approval payload hashing, expiry, cancellation, and `tool_executions` ledger | Prevents payload tampering, replay, and stale execution while keeping tool activity auditable and time-bounded. |
| ADR-009 | Atomic Redis Lua tiered rate limiting, owner-confirmed erasure, and redacted tracing adapters | Protects auth and AI endpoints from abuse, guarantees complete tenant/user cleanup, and prevents document content or secrets from leaking into external traces. |