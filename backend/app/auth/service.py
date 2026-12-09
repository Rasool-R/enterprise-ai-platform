"""Authentication business logic for registration, login, and token refresh."""

from fastapi import status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.auth.roles import OrganizationRole
from app.auth.schemas import (
    AuthOrganizationSummary,
    AuthResponse,
    AuthUserSummary,
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPairResponse,
)
from app.auth.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    get_dummy_password_hash,
    hash_password,
    needs_password_rehash,
    verify_password,
)
from app.core.config import Settings
from app.core.exceptions import AppError, ConflictError, UnauthorizedError
from app.tenants.models import Membership, Organization, User


class AuthService:
    """Handles user/organization registration, login verification, and JWT refresh."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self._session = session
        self._settings = settings

    def _build_auth_response(
        self,
        *,
        user: User,
        organization: Organization,
        role: OrganizationRole,
    ) -> AuthResponse:
        access_token = create_access_token(
            user_id=user.id,
            organization_id=organization.id,
            role=role,
            settings=self._settings,
        )
        refresh_token = create_refresh_token(
            user_id=user.id,
            organization_id=organization.id,
            role=role,
            settings=self._settings,
        )
        return AuthResponse(
            user=AuthUserSummary(
                id=user.id,
                email=user.email,
                full_name=user.full_name,
            ),
            organization=AuthOrganizationSummary(
                id=organization.id,
                name=organization.name,
                slug=organization.slug,
                role=role,
            ),
            tokens=TokenPairResponse(
                access_token=access_token,
                refresh_token=refresh_token,
                expires_in=self._settings.access_token_expire_minutes * 60,
            ),
        )

    async def register(self, data: RegisterRequest) -> AuthResponse:
        """Create a new organization, owner user, and initial membership."""
        normalized_email = str(data.email).strip().lower()
        normalized_slug = data.organization_slug.strip().lower()

        existing_user = await self._session.scalar(
            select(User.id).where(User.email == normalized_email)
        )
        if existing_user is not None:
            raise ConflictError("An account with this email already exists.")

        existing_org = await self._session.scalar(
            select(Organization.id).where(Organization.slug == normalized_slug)
        )
        if existing_org is not None:
            raise ConflictError("An organization with this slug already exists.")

        organization = Organization(
            name=data.organization_name,
            slug=normalized_slug,
        )
        user = User(
            email=normalized_email,
            full_name=data.full_name,
            password_hash=hash_password(data.password),
        )
        self._session.add_all([organization, user])
        await self._session.flush()

        membership = Membership(
            organization_id=organization.id,
            user_id=user.id,
            role=OrganizationRole.OWNER.value,
        )
        self._session.add(membership)

        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError("Email or organization slug is already in use.") from exc

        return self._build_auth_response(
            user=user,
            organization=organization,
            role=OrganizationRole.OWNER,
        )

    async def login(self, data: LoginRequest) -> AuthResponse:
        """Authenticate credentials and issue tenant-scoped JWT tokens."""
        normalized_email = str(data.email).strip().lower()
        user = await self._session.scalar(select(User).where(User.email == normalized_email))

        if user is None:
            verify_password(data.password, get_dummy_password_hash())
            raise UnauthorizedError("Invalid email or password.")

        if not verify_password(data.password, user.password_hash) or not user.is_active:
            raise UnauthorizedError("Invalid email or password.")

        memberships_result = await self._session.scalars(
            select(Membership)
            .join(Organization, Membership.organization_id == Organization.id)
            .where(
                Membership.user_id == user.id,
                Membership.is_active.is_(True),
                Organization.is_active.is_(True),
            )
            .options(selectinload(Membership.organization))
        )
        memberships = list(memberships_result.all())

        if not memberships:
            raise UnauthorizedError("Invalid email or password.")

        selected: Membership | None = None
        if data.organization_slug is not None:
            target_slug = data.organization_slug.strip().lower()
            for membership in memberships:
                if membership.organization.slug == target_slug:
                    selected = membership
                    break
            if selected is None:
                raise UnauthorizedError("Invalid email or password.")
        elif len(memberships) == 1:
            selected = memberships[0]
        else:
            raise AppError(
                "User belongs to multiple organizations; provide organization_slug.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="organization_required",
            )

        if needs_password_rehash(user.password_hash):
            user.password_hash = hash_password(data.password)
            await self._session.commit()

        return self._build_auth_response(
            user=user,
            organization=selected.organization,
            role=selected.role_enum,
        )

    async def refresh(self, data: RefreshRequest) -> AuthResponse:
        """Verify a refresh token against current DB state and issue fresh tokens."""
        payload = decode_token(
            data.refresh_token,
            settings=self._settings,
            expected_type="refresh",
        )

        membership = await self._session.scalar(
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
            .options(
                selectinload(Membership.user),
                selectinload(Membership.organization),
            )
        )
        if membership is None:
            raise UnauthorizedError("Invalid or expired authentication token.")

        return self._build_auth_response(
            user=membership.user,
            organization=membership.organization,
            role=membership.role_enum,
        )
