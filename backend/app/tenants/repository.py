"""Tenant-scoped repositories for organizations and memberships."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.auth.roles import OrganizationRole
from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext
from app.tenants.models import Membership, Organization


class OrganizationRepository:
    """Repository restricted strictly to the active tenant's organization."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        self._session = session
        self._tenant = tenant

    async def get_current(self) -> Organization | None:
        """Return the organization bound to the active tenant context."""
        result = await self._session.scalars(
            select(Organization).where(Organization.id == self._tenant.organization_id)
        )
        return result.one_or_none()


class MembershipRepository(TenantScopedRepository[Membership]):
    """Tenant-scoped repository for organization memberships."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=Membership)

    async def get_by_user_id(self, user_id: uuid.UUID) -> Membership | None:
        """Fetch a membership by user ID within the active organization."""
        stmt = self._base_query().where(Membership.user_id == user_id)
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def get_with_user(self, membership_id: uuid.UUID) -> Membership | None:
        """Fetch a membership and its associated user within the active organization."""
        stmt = (
            self._base_query()
            .where(Membership.id == membership_id)
            .options(selectinload(Membership.user))
        )
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def list_with_users(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Membership]:
        """List all memberships with user profiles for the active organization."""
        stmt = (
            self._base_query()
            .options(selectinload(Membership.user))
            .order_by(Membership.created_at.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.scalars(stmt)
        return list(result.all())

    async def count_active_owners(self) -> int:
        """Count active OWNER memberships in the current organization."""
        stmt = select(func.count(Membership.id)).where(
            Membership.organization_id == self._tenant.organization_id,
            Membership.role == OrganizationRole.OWNER.value,
            Membership.is_active.is_(True),
        )
        result = await self._session.scalars(stmt)
        return int(result.one())
