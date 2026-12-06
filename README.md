# Enterprise AI Knowledge & Workflow Platform

A multi-tenant enterprise platform for ingesting internal documents (English and Persian), answering questions with verifiable citations, and executing bounded, human-approved operational workflows over external tools.

## Problem

Organizations store critical operational knowledge—policies, contracts, technical proposals, and quarterly reports—across heterogeneous files. Standard AI assistants fail in enterprise environments due to ungrounded answers without source citations, cross-tenant data leakage, weak Persian text handling, and unsafe direct tool execution without authorization or human review.

## Architecture Overview

The platform follows a modular, security-first design documented in `docs/adr/`:

- **API & Security Perimeter:** FastAPI with strict input validation, authentication, RBAC, and tenant isolation.
- **Document Processing:** Asynchronous ingestion pipeline with content-based file validation, Persian/English Unicode normalization, structure-preserving chunking, and vector indexing in PostgreSQL (`pgvector`).
- **Deterministic RAG Engine:** Provider-agnostic LLM and embedding interfaces, tenant-scoped retrieval, grounded citation generation, and explicit insufficient-evidence handling.
- **Bounded Workflow & Tool Layer:** LangGraph stateful orchestration with step/time limits, Model Context Protocol (MCP) tool gateway with per-role allowlists, and human-in-the-loop (HITL) approval gates with payload hashing.
- **Observability:** Structured JSON logging, Prometheus metrics, Grafana dashboards, and self-hosted Langfuse tracing with content redaction.

## Repository Status

This repository currently contains the initial project metadata and foundational Architecture Decision Records (`docs/adr/`). Core application services are under active development.

## Architecture Decisions

Key technical trade-offs, security boundaries, and risk mitigations are maintained in [`docs/adr/`](docs/adr/).

## Future Improvements

Planned platform capabilities include:

- Multi-tenant authentication, RBAC, and audit logging.
- Asynchronous document ingestion for PDF, DOCX, TXT, CSV, and XLSX with conditional OCR (`eng`, `fas`).
- Hybrid retrieval, reranking, and query understanding validated through systematic ablation studies.
- Stateful LangGraph workflows for contract analysis and operational risk reporting.
- MCP tool servers (email draft/send and document/calendar integrations) protected by allowlists and human approval workflows.
- RTL-capable React + TypeScript web interface with citation viewer and approval center.
- Reproducible evaluation suite covering English, Persian, unanswerable, and adversarial prompt-injection cases.
- Production Docker Compose deployment with Prometheus, Grafana, and self-hosted Langfuse.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.