"""Tenant isolation primitives for application-level scoping and PostgreSQL RLS."""

import uuid
from dataclasses import dataclass
from typing import Any, TypeVar

from sqlalchemy import ForeignKey, Select, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from app.auth.roles import OrganizationRole, Permission, has_permission
from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

T = TypeVar("T", bound=tuple[Any, ...])


class TenantScopedMixin:
    """Mixin adding a mandatory, indexed organization_id foreign key."""

    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


class TenantEntity(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Abstract base class for tenant-owned ORM models."""

    __abstract__ = True


@dataclass(frozen=True, slots=True)
class TenantContext:
    """Verified actor and tenant scope bound to an authenticated request."""

    user_id: uuid.UUID
    organization_id: uuid.UUID
    role: OrganizationRole

    def has_permission(self, permission: Permission) -> bool:
        """Return True if the actor's role grants the given permission."""
        return has_permission(self.role, permission)


def scope_query_to_tenant(
    stmt: Select[T],
    model: type[TenantScopedMixin],
    organization_id: uuid.UUID,
) -> Select[T]:
    """Attach a mandatory tenant filter to a SQLAlchemy SELECT statement."""
    return stmt.where(model.organization_id == organization_id)


async def apply_rls_tenant_context(
    session: AsyncSession,
    organization_id: uuid.UUID,
) -> None:
    """Set the transaction-local PostgreSQL tenant GUC for RLS policies."""
    await session.execute(
        text("SELECT set_config('app.current_organization_id', :org_id, true)"),
        {"org_id": str(organization_id)},
    )
