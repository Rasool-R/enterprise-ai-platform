"""Domain service for organization management, memberships, and audit logs."""

import uuid

from fastapi import status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.roles import OrganizationRole
from app.auth.security import hash_password
from app.core.exceptions import AppError, ConflictError, ForbiddenError, NotFoundError
from app.db.tenant import TenantContext
from app.tenants.audit import AuditService
from app.tenants.models import AuditLog, Membership, Organization, User
from app.tenants.repository import MembershipRepository, OrganizationRepository
from app.tenants.schemas import (
    AddMemberRequest,
    AuditLogResponse,
    CurrentUserResponse,
    MemberResponse,
    OrganizationResponse,
    UpdateMemberRequest,
    UpdateOrganizationRequest,
)


def _to_org_response(org: Organization) -> OrganizationResponse:
    return OrganizationResponse(
        id=org.id,
        name=org.name,
        slug=org.slug,
        is_active=org.is_active,
        created_at=org.created_at,
        updated_at=org.updated_at,
    )


def _to_member_response(membership: Membership, user: User) -> MemberResponse:
    return MemberResponse(
        membership_id=membership.id,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=membership.role_enum,
        is_active=membership.is_active,
        created_at=membership.created_at,
    )


def _to_audit_response(entry: AuditLog) -> AuditLogResponse:
    return AuditLogResponse(
        id=entry.id,
        organization_id=entry.organization_id,
        actor_user_id=entry.actor_user_id,
        action=entry.action,
        resource_type=entry.resource_type,
        resource_id=entry.resource_id,
        request_id=entry.request_id,
        details=entry.details,
        created_at=entry.created_at,
    )


class TenantService:
    """Tenant-scoped operations for users, organizations, memberships, and audit logs."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        self._session = session
        self._tenant = tenant
        self._org_repo = OrganizationRepository(session=session, tenant=tenant)
        self._member_repo = MembershipRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    async def get_current_user(self) -> CurrentUserResponse:
        """Return the authenticated caller's profile and active organization role."""
        result = await self._session.scalars(select(User).where(User.id == self._tenant.user_id))
        user = result.one_or_none()
        if user is None:
            raise NotFoundError("Authenticated user not found.")
        return CurrentUserResponse(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            is_active=user.is_active,
            organization_id=self._tenant.organization_id,
            role=self._tenant.role,
        )

    async def get_current_organization(self) -> OrganizationResponse:
        """Return metadata for the active tenant organization."""
        org = await self._org_repo.get_current()
        if org is None:
            raise NotFoundError("Organization not found.")
        return _to_org_response(org)

    async def update_current_organization(
        self,
        data: UpdateOrganizationRequest,
    ) -> OrganizationResponse:
        """Update organization metadata and emit an audit log entry."""
        org = await self._org_repo.get_current()
        if org is None:
            raise NotFoundError("Organization not found.")

        previous_name = org.name
        org.name = data.name
        self._audit.record(
            action="organization.updated",
            resource_type="organization",
            resource_id=org.id,
            details={"previous_name": previous_name, "new_name": data.name},
        )
        await self._session.commit()
        await self._session.refresh(org)
        return _to_org_response(org)

    async def list_members(self, *, limit: int = 100, offset: int = 0) -> list[MemberResponse]:
        """List members belonging to the active organization."""
        memberships = await self._member_repo.list_with_users(limit=limit, offset=offset)
        return [_to_member_response(m, m.user) for m in memberships]

    async def add_member(self, data: AddMemberRequest) -> MemberResponse:
        """Add an existing or new user to the active organization with RBAC checks."""
        if data.role == OrganizationRole.OWNER and self._tenant.role != OrganizationRole.OWNER:
            raise ForbiddenError("Only an organization owner can assign the owner role.")

        normalized_email = str(data.email).strip().lower()
        user_result = await self._session.scalars(
            select(User).where(User.email == normalized_email)
        )
        user = user_result.one_or_none()
        created_new_user = False

        if user is None:
            if data.password is None:
                raise AppError(
                    "Password is required when creating a new user account.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="initial_password_required",
                )
            user = User(
                email=normalized_email,
                full_name=data.full_name,
                password_hash=hash_password(data.password),
            )
            self._session.add(user)
            await self._session.flush()
            created_new_user = True
        else:
            existing = await self._member_repo.get_by_user_id(user.id)
            if existing is not None:
                raise ConflictError("User is already a member of this organization.")

        membership = Membership(
            organization_id=self._tenant.organization_id,
            user_id=user.id,
            role=data.role.value,
        )
        self._member_repo.add(membership)
        await self._session.flush()

        self._audit.record(
            action="membership.created",
            resource_type="membership",
            resource_id=membership.id,
            details={
                "target_user_id": str(user.id),
                "assigned_role": data.role.value,
                "created_new_user": created_new_user,
            },
        )

        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError("User is already a member of this organization.") from exc

        await self._session.refresh(membership)
        return _to_member_response(membership, user)

    async def update_member(
        self,
        membership_id: uuid.UUID,
        data: UpdateMemberRequest,
    ) -> MemberResponse:
        """Update a member's role or active status within the active organization."""
        membership = await self._member_repo.get_with_user(membership_id)
        if membership is None:
            raise NotFoundError("Membership not found.")

        current_role = membership.role_enum
        new_role = data.role if data.role is not None else current_role
        new_active = data.is_active if data.is_active is not None else membership.is_active

        if self._tenant.role != OrganizationRole.OWNER and (
            current_role == OrganizationRole.OWNER or new_role == OrganizationRole.OWNER
        ):
            raise ForbiddenError("Only an organization owner can modify or assign owner roles.")

        removing_owner = (
            current_role == OrganizationRole.OWNER
            and membership.is_active
            and (new_role != OrganizationRole.OWNER or not new_active)
        )
        if removing_owner:
            active_owners = await self._member_repo.count_active_owners()
            if active_owners <= 1:
                raise ConflictError("Cannot demote or deactivate the last active owner.")

        previous_state = {
            "role": current_role.value,
            "is_active": membership.is_active,
        }
        membership.role = new_role.value
        membership.is_active = new_active

        self._audit.record(
            action="membership.updated",
            resource_type="membership",
            resource_id=membership.id,
            details={
                "target_user_id": str(membership.user_id),
                "previous": previous_state,
                "updated": {"role": new_role.value, "is_active": new_active},
            },
        )

        await self._session.commit()
        await self._session.refresh(membership)
        return _to_member_response(membership, membership.user)

    async def list_audit_logs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        action: str | None = None,
        resource_type: str | None = None,
    ) -> list[AuditLogResponse]:
        """List audit log records scoped to the active organization."""
        entries = await self._audit.list_logs(
            limit=limit,
            offset=offset,
            action=action,
            resource_type=resource_type,
        )
        return [_to_audit_response(entry) for entry in entries]
