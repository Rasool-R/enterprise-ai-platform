"""Organization roles and static RBAC permission matrix."""

from enum import StrEnum


class OrganizationRole(StrEnum):
    """Supported roles assigned to a user within an organization."""

    OWNER = "owner"
    ADMIN = "admin"
    APPROVER = "approver"
    MEMBER = "member"
    VIEWER = "viewer"


class Permission(StrEnum):
    """Fine-grained capabilities enforced on API routes and MCP tools."""

    ORG_READ = "org:read"
    ORG_MANAGE = "org:manage"
    MEMBERS_READ = "members:read"
    MEMBERS_MANAGE = "members:manage"
    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_WRITE = "documents:write"
    DOCUMENTS_DELETE = "documents:delete"
    RAG_QUERY = "rag:query"
    WORKFLOWS_READ = "workflows:read"
    WORKFLOWS_RUN = "workflows:run"
    APPROVALS_READ = "approvals:read"
    APPROVALS_DECIDE = "approvals:decide"
    TOOLS_EXECUTE = "tools:execute"
    AUDIT_READ = "audit:read"


ROLE_PERMISSIONS: dict[OrganizationRole, frozenset[Permission]] = {
    OrganizationRole.VIEWER: frozenset(
        {
            Permission.ORG_READ,
            Permission.DOCUMENTS_READ,
            Permission.RAG_QUERY,
            Permission.WORKFLOWS_READ,
        }
    ),
    OrganizationRole.MEMBER: frozenset(
        {
            Permission.ORG_READ,
            Permission.MEMBERS_READ,
            Permission.DOCUMENTS_READ,
            Permission.DOCUMENTS_WRITE,
            Permission.RAG_QUERY,
            Permission.WORKFLOWS_READ,
            Permission.WORKFLOWS_RUN,
            Permission.APPROVALS_READ,
        }
    ),
    OrganizationRole.APPROVER: frozenset(
        {
            Permission.ORG_READ,
            Permission.MEMBERS_READ,
            Permission.DOCUMENTS_READ,
            Permission.DOCUMENTS_WRITE,
            Permission.RAG_QUERY,
            Permission.WORKFLOWS_READ,
            Permission.WORKFLOWS_RUN,
            Permission.APPROVALS_READ,
            Permission.APPROVALS_DECIDE,
            Permission.TOOLS_EXECUTE,
        }
    ),
    OrganizationRole.ADMIN: frozenset(
        {
            Permission.ORG_READ,
            Permission.ORG_MANAGE,
            Permission.MEMBERS_READ,
            Permission.MEMBERS_MANAGE,
            Permission.DOCUMENTS_READ,
            Permission.DOCUMENTS_WRITE,
            Permission.DOCUMENTS_DELETE,
            Permission.RAG_QUERY,
            Permission.WORKFLOWS_READ,
            Permission.WORKFLOWS_RUN,
            Permission.APPROVALS_READ,
            Permission.APPROVALS_DECIDE,
            Permission.TOOLS_EXECUTE,
            Permission.AUDIT_READ,
        }
    ),
    OrganizationRole.OWNER: frozenset(Permission),
}


def has_permission(role: OrganizationRole, permission: Permission) -> bool:
    """Return True if the role grants the requested permission."""
    return permission in ROLE_PERMISSIONS[role]
