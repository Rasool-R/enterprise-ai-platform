"""Unit tests for audit redaction, tenant service guards, and organization route RBAC."""

import uuid
from collections.abc import AsyncIterator
from typing import cast

import pytest
from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.core.exceptions import AppError, ConflictError, ForbiddenError
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.tenants.audit import sanitize_audit_details
from app.tenants.models import Membership, User
from app.tenants.schemas import AddMemberRequest, UpdateMemberRequest
from app.tenants.service import TenantService
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession


class _FakeScalarResult:
    def __init__(self, value: object) -> None:
        self._value = value

    def one_or_none(self) -> object:
        return self._value

    def one(self) -> object:
        return self._value

    def all(self) -> list[object]:
        if isinstance(self._value, list):
            return self._value
        return []


class _SequencedSession:
    """Minimal async session double returning queued scalar results."""

    def __init__(self, results: list[object]) -> None:
        self._results = list(results)
        self.added: list[object] = []

    async def scalars(self, _stmt: object) -> _FakeScalarResult:
        value = self._results.pop(0) if self._results else None
        return _FakeScalarResult(value)

    def add(self, entity: object) -> None:
        self.added.append(entity)


def test_sanitize_audit_details_redacts_sensitive_fields_and_formats_uuids() -> None:
    sample_id = uuid.uuid4()
    cleaned = sanitize_audit_details(
        {
            "target_user_id": sample_id,
            "password": "plain-password",
            "document_content": "secret contract clause",
            "nested": {
                "api_key": "sk-secret",
                "role": "admin",
            },
            "items": [{"access_token": "jwt-tok", "status": "ok"}],
        }
    )

    assert cleaned["target_user_id"] == str(sample_id)
    assert cleaned["password"] == "[REDACTED]"
    assert cleaned["document_content"] == "[REDACTED]"
    assert cleaned["nested"]["api_key"] == "[REDACTED]"
    assert cleaned["nested"]["role"] == "admin"
    assert cleaned["items"][0]["access_token"] == "[REDACTED]"
    assert cleaned["items"][0]["status"] == "ok"


def test_update_member_request_requires_at_least_one_field() -> None:
    with pytest.raises(ValidationError):
        UpdateMemberRequest()


async def test_admin_cannot_assign_owner_role_or_create_user_without_password() -> None:
    admin_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.ADMIN,
    )
    service = TenantService(cast(AsyncSession, _SequencedSession([])), admin_ctx)

    with pytest.raises(ForbiddenError):
        await service.add_member(
            AddMemberRequest(
                email="new-owner@acme.example",
                full_name="New Owner",
                password="StrongPassword123!",
                role=OrganizationRole.OWNER,
            )
        )

    service_no_pw = TenantService(cast(AsyncSession, _SequencedSession([None])), admin_ctx)
    with pytest.raises(AppError) as exc_info:
        await service_no_pw.add_member(
            AddMemberRequest(
                email="brand-new@acme.example",
                full_name="Brand New",
                role=OrganizationRole.MEMBER,
            )
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "initial_password_required"


async def test_admin_cannot_modify_owner_and_last_owner_is_protected() -> None:
    org_id = uuid.uuid4()
    owner_user = User(
        id=uuid.uuid4(),
        email="owner@acme.example",
        full_name="Org Owner",
        password_hash="hashed",
        is_active=True,
    )
    owner_membership = Membership(
        id=uuid.uuid4(),
        organization_id=org_id,
        user_id=owner_user.id,
        role=OrganizationRole.OWNER.value,
        is_active=True,
    )
    owner_membership.user = owner_user

    admin_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
    )
    admin_service = TenantService(
        cast(AsyncSession, _SequencedSession([owner_membership])),
        admin_ctx,
    )
    with pytest.raises(ForbiddenError):
        await admin_service.update_member(
            owner_membership.id,
            UpdateMemberRequest(role=OrganizationRole.MEMBER),
        )

    owner_ctx = TenantContext(
        user_id=owner_user.id,
        organization_id=org_id,
        role=OrganizationRole.OWNER,
    )
    owner_service = TenantService(
        cast(AsyncSession, _SequencedSession([owner_membership, 1])),
        owner_ctx,
    )
    with pytest.raises(ConflictError):
        await owner_service.update_member(
            owner_membership.id,
            UpdateMemberRequest(is_active=False),
        )


async def test_organization_and_audit_routes_enforce_rbac_permissions(app: FastAPI) -> None:
    org_id = uuid.uuid4()
    viewer_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.VIEWER,
    )

    async def _viewer_tenant() -> TenantContext:
        return viewer_ctx

    async def _fake_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, _SequencedSession([]))

    app.dependency_overrides[get_tenant_context] = _viewer_tenant
    app.dependency_overrides[get_db_session] = _fake_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        patch_org = await client.patch(
            "/api/v1/organizations/current",
            json={"name": "Unauthorized Rename"},
        )
        assert patch_org.status_code == 403

        list_members = await client.get("/api/v1/organizations/current/members")
        assert list_members.status_code == 403

        add_member = await client.post(
            "/api/v1/organizations/current/members",
            json={
                "email": "member@acme.example",
                "full_name": "Member",
                "password": "StrongPassword123!",
                "role": "member",
            },
        )
        assert add_member.status_code == 403

        audit_logs = await client.get("/api/v1/organizations/current/audit-logs")
        assert audit_logs.status_code == 403

    admin_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.ADMIN,
    )

    async def _admin_tenant() -> TenantContext:
        return admin_ctx

    app.dependency_overrides[get_tenant_context] = _admin_tenant

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        audit_ok = await client.get("/api/v1/organizations/current/audit-logs")
        assert audit_ok.status_code == 200
        assert audit_ok.json() == []
