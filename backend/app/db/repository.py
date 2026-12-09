"""Base repository enforcing mandatory tenant isolation on reads and writes."""

import uuid
from typing import Generic, TypeVar

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ForbiddenError
from app.db.tenant import TenantContext, TenantEntity

ModelT = TypeVar("ModelT", bound=TenantEntity)


class TenantScopedRepository(Generic[ModelT]):
    """Generic repository that binds every query and mutation to one organization."""

    def __init__(
        self,
        session: AsyncSession,
        tenant: TenantContext,
        model: type[ModelT],
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._model = model

    @property
    def organization_id(self) -> uuid.UUID:
        """Return the active tenant organization ID."""
        return self._tenant.organization_id

    def _base_query(self) -> Select[tuple[ModelT]]:
        return select(self._model).where(
            self._model.organization_id == self._tenant.organization_id
        )

    async def get_by_id(self, entity_id: uuid.UUID) -> ModelT | None:
        """Fetch an entity by primary key within the active tenant scope."""
        stmt = self._base_query().where(self._model.id == entity_id)
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def list_all(self, *, limit: int = 100, offset: int = 0) -> list[ModelT]:
        """List entities belonging to the active tenant."""
        stmt = (
            self._base_query()
            .order_by(self._model.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.scalars(stmt)
        return list(result.all())

    def add(self, entity: ModelT) -> ModelT:
        """Stage a new entity after verifying it belongs to the active tenant."""
        raw_org_id = entity.__dict__.get("organization_id")
        if raw_org_id is None:
            entity.organization_id = self._tenant.organization_id
        elif raw_org_id != self._tenant.organization_id:
            raise ForbiddenError("Cross-tenant write operation is not permitted.")

        self._session.add(entity)
        return entity

    async def delete_by_id(self, entity_id: uuid.UUID) -> bool:
        """Delete an entity only if it exists inside the active tenant scope."""
        entity = await self.get_by_id(entity_id)
        if entity is None:
            return False
        await self._session.delete(entity)
        return True
