"""Integration tests for registration, login, and refresh endpoints against PostgreSQL."""

import pytest
from app.auth.roles import OrganizationRole
from app.tenants.models import Membership, Organization, User
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.db


async def test_register_login_and_refresh_flow(db_client: AsyncClient) -> None:
    register_response = await db_client.post(
        "/api/v1/auth/register",
        json={
            "email": "Owner@Acme.Example",
            "password": "StrongPassword123!",
            "full_name": "Sara Rahimi",
            "organization_name": "Acme Corp",
            "organization_slug": "acme-corp",
        },
    )
    assert register_response.status_code == 201
    reg_body = register_response.json()
    assert reg_body["user"]["email"] == "owner@acme.example"
    assert reg_body["organization"]["slug"] == "acme-corp"
    assert reg_body["organization"]["role"] == OrganizationRole.OWNER.value
    assert reg_body["tokens"]["token_type"] == "bearer"
    assert reg_body["tokens"]["access_token"]
    assert reg_body["tokens"]["refresh_token"]

    login_response = await db_client.post(
        "/api/v1/auth/login",
        json={
            "email": "owner@acme.example",
            "password": "StrongPassword123!",
        },
    )
    assert login_response.status_code == 200
    login_body = login_response.json()
    assert login_body["user"]["id"] == reg_body["user"]["id"]
    assert login_body["organization"]["id"] == reg_body["organization"]["id"]

    refresh_response = await db_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": login_body["tokens"]["refresh_token"]},
    )
    assert refresh_response.status_code == 200
    ref_body = refresh_response.json()
    assert ref_body["tokens"]["access_token"] != login_body["tokens"]["access_token"]
    assert ref_body["organization"]["role"] == OrganizationRole.OWNER.value


async def test_register_rejects_duplicate_email_or_slug(db_client: AsyncClient) -> None:
    payload = {
        "email": "dup@acme.example",
        "password": "StrongPassword123!",
        "full_name": "Ali Karimi",
        "organization_name": "Acme One",
        "organization_slug": "acme-one",
    }
    first = await db_client.post("/api/v1/auth/register", json=payload)
    assert first.status_code == 201

    dup_email = await db_client.post(
        "/api/v1/auth/register",
        json={**payload, "organization_slug": "acme-two"},
    )
    assert dup_email.status_code == 409
    assert dup_email.json()["error_code"] == "conflict"

    dup_slug = await db_client.post(
        "/api/v1/auth/register",
        json={**payload, "email": "other@acme.example"},
    )
    assert dup_slug.status_code == 409
    assert dup_slug.json()["error_code"] == "conflict"


async def test_login_rejects_wrong_password_and_unknown_email(db_client: AsyncClient) -> None:
    await db_client.post(
        "/api/v1/auth/register",
        json={
            "email": "user@acme.example",
            "password": "StrongPassword123!",
            "full_name": "Neda Azizi",
            "organization_name": "Acme Auth",
            "organization_slug": "acme-auth",
        },
    )

    wrong_pw = await db_client.post(
        "/api/v1/auth/login",
        json={"email": "user@acme.example", "password": "WrongPassword!"},
    )
    assert wrong_pw.status_code == 401

    unknown = await db_client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@acme.example", "password": "StrongPassword123!"},
    )
    assert unknown.status_code == 401


async def test_refresh_rejects_access_token_and_deactivated_user(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    reg = await db_client.post(
        "/api/v1/auth/register",
        json={
            "email": "revoked@acme.example",
            "password": "StrongPassword123!",
            "full_name": "Reza Moradi",
            "organization_name": "Acme Revoke",
            "organization_slug": "acme-revoke",
        },
    )
    tokens = reg.json()["tokens"]

    wrong_kind = await db_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["access_token"]},
    )
    assert wrong_kind.status_code == 401

    async with db_session_factory() as session:
        user = await session.scalar(select(User).where(User.email == "revoked@acme.example"))
        assert user is not None
        user.is_active = False
        await session.commit()

    deactivated = await db_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert deactivated.status_code == 401


async def test_login_requires_slug_when_user_has_multiple_organizations(
    db_client: AsyncClient,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    reg = await db_client.post(
        "/api/v1/auth/register",
        json={
            "email": "multi@acme.example",
            "password": "StrongPassword123!",
            "full_name": "Mina Hosseini",
            "organization_name": "Org Alpha",
            "organization_slug": "org-alpha",
        },
    )
    user_id = reg.json()["user"]["id"]

    async with db_session_factory() as session:
        org_beta = Organization(name="Org Beta", slug="org-beta")
        session.add(org_beta)
        await session.flush()
        session.add(
            Membership(
                organization_id=org_beta.id,
                user_id=user_id,
                role=OrganizationRole.MEMBER.value,
            )
        )
        await session.commit()

    ambiguous = await db_client.post(
        "/api/v1/auth/login",
        json={"email": "multi@acme.example", "password": "StrongPassword123!"},
    )
    assert ambiguous.status_code == 400
    assert ambiguous.json()["error_code"] == "organization_required"

    scoped = await db_client.post(
        "/api/v1/auth/login",
        json={
            "email": "multi@acme.example",
            "password": "StrongPassword123!",
            "organization_slug": "org-beta",
        },
    )
    assert scoped.status_code == 200
    assert scoped.json()["organization"]["slug"] == "org-beta"
    assert scoped.json()["organization"]["role"] == OrganizationRole.MEMBER.value
