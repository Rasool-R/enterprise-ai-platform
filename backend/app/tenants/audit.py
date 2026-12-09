"""Content-free audit logging repository and service."""

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_request_id
from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext
from app.tenants.models import AuditLog

_SENSITIVE_KEY_FRAGMENTS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "credential",
        "document_content",
        "raw_text",
        "body",
    }
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if _is_sensitive_key(str(k)) else _sanitize_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def sanitize_audit_details(details: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of audit metadata with sensitive or content keys redacted."""
    if not details:
        return {}
    sanitized = _sanitize_value(details)
    return sanitized if isinstance(sanitized, dict) else {}


class AuditLogRepository(TenantScopedRepository[AuditLog]):
    """Tenant-scoped repository for append-only audit log records."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=AuditLog)

    async def list_recent(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        action: str | None = None,
        resource_type: str | None = None,
    ) -> list[AuditLog]:
        """List recent audit entries for the active tenant with optional filters."""
        stmt = self._base_query()
        if action is not None:
            stmt = stmt.where(AuditLog.action == action)
        if resource_type is not None:
            stmt = stmt.where(AuditLog.resource_type == resource_type)
        stmt = stmt.order_by(AuditLog.created_at.desc()).limit(limit).offset(offset)
        result = await self._session.scalars(stmt)
        return list(result.all())


class AuditService:
    """Service for recording and querying tenant-scoped audit events."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        self._tenant = tenant
        self._repo = AuditLogRepository(session=session, tenant=tenant)

    def record(
        self,
        *,
        action: str,
        resource_type: str,
        resource_id: uuid.UUID | str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditLog:
        """Stage a sanitized audit event inside the current database transaction."""
        entry = AuditLog(
            organization_id=self._tenant.organization_id,
            actor_user_id=self._tenant.user_id,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            request_id=get_request_id(),
            details=sanitize_audit_details(details),
        )
        return self._repo.add(entry)

    async def list_logs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        action: str | None = None,
        resource_type: str | None = None,
    ) -> list[AuditLog]:
        """Return recent audit entries scoped to the active tenant."""
        return await self._repo.list_recent(
            limit=limit,
            offset=offset,
            action=action,
            resource_type=resource_type,
        )
