"""Database integration tests verifying repository tenant isolation and RLS GUC."""

import uuid

import pytest
from app.auth.roles import OrganizationRole
from app.auth.security import hash_password
from app.db.tenant import TenantContext, apply_rls_tenant_context
from app.tenants.models import Membership, Organization, User
from app.tenants.repository import MembershipRepository, OrganizationRepository
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytestmark = pytest.mark.db


async def test_repositories_and_rls_guc_isolate_tenants(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with db_session_factory() as session:
        org_a = Organization(name="Tenant A", slug="tenant-a")
        org_b = Organization(name="Tenant B", slug="tenant-b")
        user_a = User(
            email="a@tenant.example",
            full_name="User A",
            password_hash=hash_password("StrongPass123!"),
        )
        user_b = User(
            email="b@tenant.example",
            full_name="User B",
            password_hash=hash_password("StrongPass123!"),
        )
        session.add_all([org_a, org_b, user_a, user_b])
        await session.flush()

        mem_a = Membership(
            organization_id=org_a.id,
            user_id=user_a.id,
            role=OrganizationRole.OWNER.value,
        )
        mem_b = Membership(
            organization_id=org_b.id,
            user_id=user_b.id,
            role=OrganizationRole.OWNER.value,
        )
        session.add_all([mem_a, mem_b])
        await session.commit()

        ctx_a = TenantContext(
            user_id=user_a.id,
            organization_id=org_a.id,
            role=OrganizationRole.OWNER,
        )
        await apply_rls_tenant_context(session, org_a.id)
        active_org = await session.scalar(text("SELECT app_current_organization_id()"))
        assert uuid.UUID(str(active_org)) == org_a.id

        mem_repo_a = MembershipRepository(session, ctx_a)
        assert await mem_repo_a.get_by_id(mem_a.id) is not None
        assert await mem_repo_a.get_by_id(mem_b.id) is None
        assert await mem_repo_a.delete_by_id(mem_b.id) is False
        assert [m.id for m in await mem_repo_a.list_all()] == [mem_a.id]

        org_repo_a = OrganizationRepository(session, ctx_a)
        current_org = await org_repo_a.get_current()
        assert current_org is not None
        assert current_org.id == org_a.id
