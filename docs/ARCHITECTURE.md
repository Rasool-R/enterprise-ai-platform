# System Architecture

## Design Priorities

1. **Security and Tenant Isolation First:** Every data-bearing table and repository operation is scoped to an organization UUID, reinforced by PostgreSQL Row-Level Security (RLS).
2. **Deterministic Code Before LLMs:** File validation, deduplication, normalization, chunk offset tracking, RBAC enforcement, and citation index validation run in deterministic Python/SQL code; LLMs are invoked only for synthesis and structured planning.
3. **Provider Abstraction:** Chat completion (`LLMProvider`), embeddings (`EmbeddingProvider`), binary storage (`StorageBackend`), text extraction (`ExtractorRegistry`), and retrieval (`ChunkRetriever`) sit behind typed interfaces for offline testing and vendor portability.
4. **Bounded, Auditable Agency:** Agent workflows use a minimal two-node LangGraph cycle (`plan` <-> `execute_tool`) with explicit `max_steps` limits and mandatory HITL interrupts on high-impact tools.

## Component Topology

```mermaid
flowchart TB
    subgraph ClientLayer["Client Layer (Untrusted)"]
        Browser["React / TypeScript SPA\n(LTR & RTL)"]
    end

    subgraph ApiLayer["FastAPI Application Layer"]
        MW["RequestContextMiddleware\n(X-Request-ID + Structlog + Metrics)"]
        Deps["Auth & RBAC Dependencies\n(JWT Verification + DB Role Check + SET LOCAL RLS)"]
        Routes["REST Routers\n(auth, users, organizations, documents, rag, tools, workflows, approvals)"]
    end

    subgraph DomainLayer["Domain & AI Services"]
        Ingest["IngestionPipeline\n(PDF/TXT -> Normalizer -> Chunker -> Embedder)"]
        RagSvc["RagService\n(PgVectorDenseRetriever + Citation Gate)"]
        WfSvc["WorkflowService + WorkflowAgent\n(LangGraph StateGraph + HITL Pause/Resume)"]
        ToolReg["ToolRegistry\n(MCP Schema + Pydantic + RBAC + Approval Gate)"]
        Audit["AuditService\n(Redacted Metadata-Only Logs)"]
    end

    subgraph DataLayer["Persistence & External Services"]
        PG[("PostgreSQL 16 + pgvector\n(Forced RLS)")]
        Redis[("Redis 7.4")]
        ObjStore[("LocalStorageBackend\n(S3-Compatible Interface)")]
        ExtLLM["OpenAI-Compatible\nLLM & Embedding API"]
    end

    Browser --> MW --> Deps --> Routes
    Routes --> Ingest & RagSvc & WfSvc & ToolReg
    Ingest --> ObjStore & PG & ExtLLM & Audit
    RagSvc --> PG & ExtLLM & Audit
    WfSvc --> ToolReg & PG & ExtLLM & Audit
    ToolReg --> RagSvc & PG & Audit
    MW --> Redis
```

## Core Data Flows

### 1. Document Ingestion Flow

1. `POST /api/v1/documents` streams the upload with an early byte-size cutoff (`MAX_UPLOAD_SIZE_BYTES`), sanitizes the filename, inspects binary signatures and OOXML archives (blocking executables, path traversal, zip bombs, and VBA macros), and computes SHA-256 for per-tenant deduplication.
2. Binary payloads are written atomically under `<organization_id>/<document_id>/original.<ext>` via `StorageBackend`.
3. `POST /api/v1/documents/{id}/ingest` runs idempotently through extraction (`PyMuPDF` or `TxtExtractor`), English/Persian Unicode normalization, structure-preserving chunking (preserving `page_number`, `section_title`, `char_start`, `char_end`), and batched embedding generation into `chunk_embeddings` with `embedding_model`, `embedding_version`, and `embedding_dim`.
4. `IngestionPipeline.reembed_document` stages new embeddings with `is_active=false` and performs an atomic cutover in a single database transaction so active reads experience zero downtime.

### 2. Grounded RAG Query Flow

1. `POST /api/v1/rag/query` normalizes the query, embeds it with the active `EmbeddingProvider`, and queries `PgVectorDenseRetriever` filtered by `organization_id`, `is_active=true`, `embedding_model`, `embedding_version`, `embedding_dim`, and `Document.status == 'ready'`.
2. If no chunks pass `min_score`, the service short-circuits without calling the LLM and returns a localized `insufficient_evidence=true` response.
3. Retrieved chunks are wrapped inside `<evidence>` / `<source id="N">` tags with explicit anti-injection system instructions.
4. Post-generation verification parses inline `[N]` markers. Any answer starting with `INSUFFICIENT_EVIDENCE` or lacking valid citations is never marked `grounded=true`.

### 3. LangGraph Agent & HITL Approval Flow

1. `POST /api/v1/workflows/runs` persists a `WorkflowRun` and invokes the compiled LangGraph `StateGraph`.
2. In `_plan_node`, the LLM receives MCP tool schemas filtered by the caller's role and returns a strict JSON decision (`call_tool` or `finish`).
3. In `_execute_tool_node`, `ToolRegistry.execute` validates arguments via Pydantic (`extra="forbid"`), enforces RBAC, and checks `requires_approval`.
4. Read-only tools execute immediately and loop back to `plan` until `finish` or `max_steps`.
5. High-impact tools return `requires_approval=true` without executing side effects. `WorkflowService` persists a pending `ApprovalRequest` and sets the run to `awaiting_approval`.
6. When an `approver`, `admin`, or `owner` calls `POST /api/v1/approvals/{id}/approve`, the tool executes with `approved=True`, results are appended to the run snapshot, and LangGraph resumes from the persisted state. Calling `reject` halts the run as `rejected` with zero side effects.

## Architectural Decision Log (ADR)

| ID | Decision | Rationale & Trade-offs |
| --- | --- | --- |
| ADR-001 | PostgreSQL 16 + `pgvector` as unified transactional and vector store | Avoids dual-write sync issues between a relational DB and a separate vector DB; enables transactional tenant RLS and cascade deletion across documents, chunks, and embeddings. |
| ADR-002 | Forced PostgreSQL RLS alongside `TenantScopedRepository` | Defense in depth: repository code filters by `organization_id`, and `SET LOCAL app.current_organization_id` enforces database-level isolation even on raw SQL queries under non-superuser roles. |
| ADR-003 | Minimal LangGraph `StateGraph` without LangChain retrieval chains | Keeps retrieval, citation parsing, tool authorization, and cost accounting transparent, strictly typed (`mypy --strict`), and easy to test offline without heavy framework coupling. |
| ADR-004 | Direct OpenAI-compatible HTTP clients (`httpx`) for LLM and Embeddings | Works with OpenAI, Groq, vLLM, LiteLLM, or local gateways purely via `LLM_API_BASE_URL` and `EMBEDDING_API_BASE_URL`, with deterministic `MockTransport` tests and explicit token/cost calculation. |
| ADR-005 | Isolated `MetricsCollector` per FastAPI app instance | Prevents global Prometheus registry collisions across isolated test instances while exposing standard `/metrics` scraping in production. |