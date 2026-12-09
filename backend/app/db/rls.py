"""Reusable PostgreSQL Row-Level Security (RLS) policy helpers for migrations."""

import re

_VALID_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def _validate_table_name(table_name: str) -> str:
    if not _VALID_IDENTIFIER_RE.match(table_name):
        raise ValueError(f"Invalid PostgreSQL table identifier: {table_name!r}")
    return table_name


def enable_tenant_rls_statements(table_name: str) -> tuple[str, ...]:
    """Return SQL DDL statements enabling strict tenant RLS on a table."""
    safe_table = _validate_table_name(table_name)
    policy_name = f"tenant_isolation_{safe_table}"
    return (
        f"ALTER TABLE {safe_table} ENABLE ROW LEVEL SECURITY",
        f"ALTER TABLE {safe_table} FORCE ROW LEVEL SECURITY",
        (
            f"CREATE POLICY {policy_name} ON {safe_table} "
            f"USING (organization_id = app_current_organization_id()) "
            f"WITH CHECK (organization_id = app_current_organization_id())"
        ),
    )


def disable_tenant_rls_statements(table_name: str) -> tuple[str, ...]:
    """Return SQL DDL statements removing tenant RLS from a table."""
    safe_table = _validate_table_name(table_name)
    policy_name = f"tenant_isolation_{safe_table}"
    return (
        f"DROP POLICY IF EXISTS {policy_name} ON {safe_table}",
        f"ALTER TABLE {safe_table} NO FORCE ROW LEVEL SECURITY",
        f"ALTER TABLE {safe_table} DISABLE ROW LEVEL SECURITY",
    )
