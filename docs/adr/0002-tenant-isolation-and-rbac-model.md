# ADR 0002: Multi-Tenant Isolation and RBAC Data Model

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Every organization operating on the platform requires strict isolation of documents, embeddings, workflows, approvals, tool executions, and audit records. Users may belong to multiple organizations with different roles in each organization.

## Decisions

### 1. Core Identity & Tenancy Entities
- `organizations`: Tenant boundary entity with unique `slug` and active status.
- `users`: Global identity records with unique normalized lowercase `email` and salted password hash.
- `memberships`: Join entity binding `(organization_id, user_id)` uniquely with an explicit role constrained by database `CHECK` rules.

### 2. Role & Permission Model
Roles are stored as constrained strings (`owner`, `admin`, `approver`, `member`, `viewer`) rather than PostgreSQL native `ENUM` types to simplify forward/backward schema migrations. Permissions are mapped statically in code (`app/auth/roles.py`) so every protected route and MCP tool check evaluates explicit capability grants.

### 3. Defense-in-Depth Tenant Isolation
- **Application Layer (Mandatory):** All tenant-owned ORM models inherit `TenantScopedMixin` (`organization_id NOT NULL`, indexed, `ON DELETE CASCADE`) and queries pass through `scope_query_to_tenant` using verified `TenantContext` derived from JWT + active membership.
- **Database Layer (RLS-Ready):** PostgreSQL defines `app_current_organization_id()` reading the transaction-local setting `app.current_organization_id` (`set_config(..., true)`), preventing cross-request leakage over pooled connections and enabling row-level security policies on tenant-owned domain tables.

## Consequences

- Identity resolution tables (`users`, `organizations`, `memberships`) are filtered at the application/repository layer so authenticated users can resolve their organization memberships during login and tenant selection.
- Deleting an organization cascades cleanly to dependent relational records, while binary files and caches are removed via dedicated deletion workflows.