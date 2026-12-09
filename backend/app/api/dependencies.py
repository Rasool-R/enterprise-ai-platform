"""FastAPI dependencies for JWT authentication, tenant context, RLS, and RBAC."""

from collections.abc import Awaitable, Callable
from typing import Annotated

import structlog
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.roles import OrganizationRole, Permission
from app.auth.security import decode_token
from app.core.config import Settings
from app.core.exceptions import ForbiddenError, UnauthorizedError
from app.db.session import get_db_session
from app.db.tenant import TenantContext, apply_rls_tenant_context
from app.tenants.models import Membership, Organization, User

_bearer_scheme = HTTPBearer(auto_error=False)


async def get_tenant_context(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> TenantContext:
    """Authenticate Bearer JWT, verify active DB membership, and bind RLS context."""
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise UnauthorizedError("Authentication token is required.")

    settings: Settings = request.app.state.settings
    payload = decode_token(
        credentials.credentials,
        settings=settings,
        expected_type="access",
    )

    membership = await session.scalar(
        select(Membership)
        .join(User, Membership.user_id == User.id)
        .join(Organization, Membership.organization_id == Organization.id)
        .where(
            Membership.user_id == payload.sub,
            Membership.organization_id == payload.org_id,
            Membership.is_active.is_(True),
            User.is_active.is_(True),
            Organization.is_active.is_(True),
        )
    )
    if membership is None:
        raise UnauthorizedError("Authentication token is invalid or membership is inactive.")

    await apply_rls_tenant_context(session, membership.organization_id)

    # Always resolve role from current DB state so role downgrades apply immediately.
    current_role = membership.role_enum
    structlog.contextvars.bind_contextvars(
        user_id=str(membership.user_id),
        organization_id=str(membership.organization_id),
        role=current_role.value,
    )

    return TenantContext(
        user_id=membership.user_id,
        organization_id=membership.organization_id,
        role=current_role,
    )


def require_permission(
    *permissions: Permission,
) -> Callable[[TenantContext], Awaitable[TenantContext]]:
    """Build a FastAPI dependency enforcing all listed permissions."""

    async def _dependency(
        tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    ) -> TenantContext:
        for permission in permissions:
            if not tenant.has_permission(permission):
                raise ForbiddenError(f"Missing required permission: {permission.value}.")
        return tenant

    return _dependency


def require_roles(
    *roles: OrganizationRole,
) -> Callable[[TenantContext], Awaitable[TenantContext]]:
    """Build a FastAPI dependency restricting access to explicit organization roles."""
    allowed = frozenset(roles)

    async def _dependency(
        tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    ) -> TenantContext:
        if tenant.role not in allowed:
            raise ForbiddenError("Current organization role cannot perform this action.")
        return tenant

    return _dependency
