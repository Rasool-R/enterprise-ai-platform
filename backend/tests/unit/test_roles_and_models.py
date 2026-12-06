"""Unit tests for RBAC role permissions, ORM metadata, and tenant query scoping."""

import uuid

from sqlalchemy import select

from app.auth.roles import ROLE_PERMISSIONS, OrganizationRole, Permission, has_permission
from app.db.base import Base
from app.db.models import Membership, Organization, User
from app.db.tenant import TenantContext, scope_query_to_tenant


def test_role_permission_matrix_enforces_least_privilege() -> None:
    assert set(ROLE_PERMISSIONS.keys()) == set(OrganizationRole)
    assert ROLE_PERMISSIONS[OrganizationRole.OWNER] == frozenset(Permission)

    assert has_permission(OrganizationRole.VIEWER, Permission.RAG_QUERY)
    assert not has_permission(OrganizationRole.VIEWER, Permission.DOCUMENTS_WRITE)
    assert not has_permission(OrganizationRole.VIEWER, Permission.APPROVALS_DECIDE)
    assert not has_permission(OrganizationRole.MEMBER, Permission.APPROVALS_DECIDE)
    assert not has_permission(OrganizationRole.MEMBER, Permission.TOOLS_EXECUTE)
    assert has_permission(OrganizationRole.APPROVER, Permission.APPROVALS_DECIDE)
    assert has_permission(OrganizationRole.APPROVER, Permission.TOOLS_EXECUTE)
    assert not has_permission(OrganizationRole.APPROVER, Permission.MEMBERS_MANAGE)
    assert has_permission(OrganizationRole.ADMIN, Permission.MEMBERS_MANAGE)


def test_tenant_context_permission_helper() -> None:
    ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.APPROVER,
    )
    assert ctx.has_permission(Permission.APPROVALS_DECIDE)
    assert not ctx.has_permission(Permission.ORG_MANAGE)


def test_identity_and_tenant_tables_registered_in_metadata() -> None:
    tables = Base.metadata.tables
    assert {"organizations", "users", "memberships"}.issubset(tables.keys())
    assert Organization.__tablename__ == "organizations"
    assert User.__tablename__ == "users"
    assert Membership.__tablename__ == "memberships"

    membership_constraints = {c.name for c in tables["memberships"].constraints}
    assert "uq_memberships_org_user" in membership_constraints
    assert "ck_memberships_valid_role" in membership_constraints


def test_scope_query_to_tenant_applies_organization_filter() -> None:
    org_id = uuid.uuid4()
    stmt = scope_query_to_tenant(select(Membership), Membership, org_id)
    compiled = str(stmt.compile())
    assert "WHERE memberships.organization_id = :organization_id_1" in compiled