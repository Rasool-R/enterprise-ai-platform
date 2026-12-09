"""Organization management, membership, and audit log endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.tenants.schemas import (
    AddMemberRequest,
    AuditLogResponse,
    MemberResponse,
    OrganizationResponse,
    UpdateMemberRequest,
    UpdateOrganizationRequest,
)
from app.tenants.service import TenantService

router = APIRouter(prefix="/organizations", tags=["organizations"])


@router.get(
    "/current",
    response_model=OrganizationResponse,
    summary="Get current organization",
)
async def get_current_organization(
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.ORG_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> OrganizationResponse:
    """Return metadata for the caller's active organization."""
    service = TenantService(session=session, tenant=tenant)
    return await service.get_current_organization()


@router.patch(
    "/current",
    response_model=OrganizationResponse,
    summary="Update current organization",
)
async def update_current_organization(
    payload: UpdateOrganizationRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.ORG_MANAGE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> OrganizationResponse:
    """Update settings for the caller's active organization."""
    service = TenantService(session=session, tenant=tenant)
    return await service.update_current_organization(payload)


@router.get(
    "/current/members",
    response_model=list[MemberResponse],
    summary="List organization members",
)
async def list_members(
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.MEMBERS_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[MemberResponse]:
    """List memberships belonging to the caller's active organization."""
    service = TenantService(session=session, tenant=tenant)
    return await service.list_members(limit=limit, offset=offset)


@router.post(
    "/current/members",
    response_model=MemberResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a member to the current organization",
)
async def add_member(
    payload: AddMemberRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.MEMBERS_MANAGE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> MemberResponse:
    """Create or attach a user membership in the caller's active organization."""
    service = TenantService(session=session, tenant=tenant)
    return await service.add_member(payload)


@router.patch(
    "/current/members/{membership_id}",
    response_model=MemberResponse,
    summary="Update a member role or status",
)
async def update_member(
    membership_id: uuid.UUID,
    payload: UpdateMemberRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.MEMBERS_MANAGE))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> MemberResponse:
    """Update a membership's role or active flag within the caller's organization."""
    service = TenantService(session=session, tenant=tenant)
    return await service.update_member(membership_id, payload)


@router.get(
    "/current/audit-logs",
    response_model=list[AuditLogResponse],
    summary="List organization audit logs",
)
async def list_audit_logs(
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.AUDIT_READ))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    action: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
    resource_type: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
) -> list[AuditLogResponse]:
    """Return recent content-free audit log entries for the active organization."""
    service = TenantService(session=session, tenant=tenant)
    return await service.list_audit_logs(
        limit=limit,
        offset=offset,
        action=action,
        resource_type=resource_type,
    )
