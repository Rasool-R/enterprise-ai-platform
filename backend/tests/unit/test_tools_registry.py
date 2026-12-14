"""Unit tests for MCP schemas, allowlists, timeouts, validation, RBAC, and HITL gates."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole, Permission
from app.core.config import Settings
from app.core.exceptions import AppError, ForbiddenError, NotFoundError
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.storage.local import LocalStorageBackend
from app.tools.base import BaseTool, ToolExecutionContext, ToolRiskLevel
from app.tools.builtins import default_tool_registry
from app.tools.models import ToolExecution
from app.tools.registry import ToolRegistry
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider


class _FakeScalarList:
    def __init__(self, items: list[object]) -> None:
        self._items = items

    def all(self) -> list[object]:
        return self._items


class _FakeToolSession:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.flushed = 0
        self.committed = 0

    async def scalars(self, _stmt: object) -> _FakeScalarList:
        return _FakeScalarList([])

    def add(self, entity: object) -> None:
        self.added.append(entity)

    async def flush(self) -> None:
        self.flushed += 1

    async def commit(self) -> None:
        self.committed += 1


class _SlowInput(BaseModel):
    delay_seconds: float = 0.2


class _SlowTool(BaseTool[_SlowInput]):
    name = "slow_test_tool"
    description = "Sleeps longer than its configured timeout."
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.DOCUMENTS_READ
    requires_approval = False
    timeout_seconds = 0.05

    @property
    def input_model(self) -> type[_SlowInput]:
        return _SlowInput

    async def run(self, params: _SlowInput, ctx: ToolExecutionContext) -> dict[str, Any]:
        _ = ctx
        await asyncio.sleep(params.delay_seconds)
        return {"ok": True}


def _make_ctx(
    *,
    role: OrganizationRole,
    settings: Settings,
    tmp_path: Path,
    session: _FakeToolSession,
    approved: bool = False,
    org_id: uuid.UUID | None = None,
    record_execution: bool = False,
) -> ToolExecutionContext:
    return ToolExecutionContext(
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=org_id or uuid.uuid4(),
            role=role,
        ),
        session=cast(AsyncSession, session),
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=FakeLLMProvider(),
        storage=LocalStorageBackend(tmp_path / "tool_storage"),
        approved=approved,
        record_execution=record_execution,
    )


def test_mcp_and_openai_schemas_export_and_filter_by_role() -> None:
    registry = default_tool_registry()
    viewer = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )
    member = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.MEMBER,
    )

    viewer_names = [item["name"] for item in registry.list_mcp_schemas(tenant=viewer)]
    assert viewer_names == [
        "analyze_expiring_contracts",
        "list_documents",
        "search_knowledge_base",
    ]

    member_schemas = registry.list_mcp_schemas(tenant=member)
    member_names = [item["name"] for item in member_schemas]
    assert member_names == [
        "analyze_expiring_contracts",
        "create_compliance_ticket",
        "draft_email_notification",
        "list_documents",
        "schedule_calendar_reminder",
        "search_knowledge_base",
        "send_external_notification",
    ]

    ticket_schema = next(s for s in member_schemas if s["name"] == "create_compliance_ticket")
    assert ticket_schema["annotations"]["requiresApproval"] is True
    assert ticket_schema["annotations"]["destructiveHint"] is True
    assert "title" in ticket_schema["inputSchema"]["properties"]

    openai_tools = registry.list_openai_tools(tenant=viewer)
    assert len(openai_tools) == 3
    assert openai_tools[0]["type"] == "function"


async def test_registry_enforces_org_and_role_allowlists_and_timeout(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    registry = default_tool_registry()
    org_id = uuid.uuid4()
    registry.set_org_allowlist(org_id, {"list_documents", "draft_email_notification"})
    registry.set_role_allowlist(OrganizationRole.MEMBER, {"list_documents"})

    session = _FakeToolSession()
    member_ctx = _make_ctx(
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
        session=session,
        org_id=org_id,
        record_execution=True,
    )
    assert [t.name for t in registry.list_tools(tenant=member_ctx.tenant)] == ["list_documents"]

    with pytest.raises(ForbiddenError):
        await registry.execute(
            "draft_email_notification",
            {
                "recipient_email": "owner@acme.example",
                "subject": "Renewal",
                "message": "Contract renewal reminder.",
            },
            member_ctx,
        )
    assert any(isinstance(e, ToolExecution) and e.status == "blocked" for e in session.added)

    # Timeout enforcement returns 504 tool_timeout and records timeout execution.
    slow_registry = ToolRegistry([_SlowTool()])
    timeout_session = _FakeToolSession()
    admin_ctx = _make_ctx(
        role=OrganizationRole.ADMIN,
        settings=test_settings,
        tmp_path=tmp_path,
        session=timeout_session,
        record_execution=True,
    )
    with pytest.raises(AppError) as exc_info:
        await slow_registry.execute("slow_test_tool", {"delay_seconds": 0.25}, admin_ctx)
    assert exc_info.value.status_code == 504
    assert exc_info.value.error_code == "tool_timeout"
    assert any(isinstance(e, ToolExecution) and e.status == "timeout" for e in timeout_session.added)


async def test_registry_rejects_unknown_tool_and_invalid_arguments(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    registry = default_tool_registry()
    session = _FakeToolSession()
    ctx = _make_ctx(
        role=OrganizationRole.ADMIN,
        settings=test_settings,
        tmp_path=tmp_path,
        session=session,
    )

    with pytest.raises(NotFoundError):
        await registry.execute("non_existent_tool", {}, ctx)

    with pytest.raises(AppError) as exc_info:
        await registry.execute(
            "create_compliance_ticket",
            {"title": "Valid title", "summary": "Valid summary", "unexpected_field": 123},
            ctx,
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "invalid_tool_arguments"


async def test_high_impact_tool_requires_hitl_approval_and_rbac_on_execution(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    registry = default_tool_registry()
    payload = {
        "title": "Renew vendor SLA",
        "summary": "Vendor agreement expires in 30 days and needs renewal.",
        "priority": "high",
    }

    viewer_session = _FakeToolSession()
    viewer_ctx = _make_ctx(
        role=OrganizationRole.VIEWER,
        settings=test_settings,
        tmp_path=tmp_path,
        session=viewer_session,
        approved=False,
    )
    with pytest.raises(ForbiddenError):
        await registry.execute("create_compliance_ticket", payload, viewer_ctx)

    member_session = _FakeToolSession()
    member_ctx = _make_ctx(
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
        session=member_session,
        approved=False,
    )
    pending = await registry.execute("create_compliance_ticket", payload, member_ctx)
    assert pending.success is False
    assert pending.requires_approval is True
    assert pending.output["validated_arguments"]["priority"] == "high"
    assert member_session.added == []

    member_approved_ctx = _make_ctx(
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
        session=member_session,
        approved=True,
    )
    with pytest.raises(ForbiddenError):
        await registry.execute("create_compliance_ticket", payload, member_approved_ctx)

    approver_session = _FakeToolSession()
    approver_ctx = _make_ctx(
        role=OrganizationRole.APPROVER,
        settings=test_settings,
        tmp_path=tmp_path,
        session=approver_session,
        approved=True,
    )
    executed = await registry.execute("create_compliance_ticket", payload, approver_ctx)
    assert executed.success is True
    assert executed.requires_approval is False
    assert executed.output["status"] == "created"
    assert executed.output["ticket_id"].startswith("TKT-")
    assert len(approver_session.added) == 1
    assert approver_session.flushed == 1


async def test_tools_http_endpoints_list_and_enforce_approval_gate(app: FastAPI) -> None:
    org_id = uuid.uuid4()
    approver_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.APPROVER,
    )
    fake_session = _FakeToolSession()

    async def _approver() -> TenantContext:
        return approver_ctx

    async def _session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, fake_session)

    app.dependency_overrides[get_tenant_context] = _approver
    app.dependency_overrides[get_db_session] = _session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        listed = await client.get("/api/v1/tools")
        assert listed.status_code == 200
        assert len(listed.json()) == 7

        read_only = await client.post(
            "/api/v1/tools/list_documents/execute",
            json={"arguments": {"limit": 5}},
        )
        assert read_only.status_code == 200
        assert read_only.json()["success"] is True
        assert read_only.json()["output"]["count"] == 0

        gated = await client.post(
            "/api/v1/tools/send_external_notification/execute",
            json={
                "arguments": {
                    "recipient_email": "legal@acme.example",
                    "subject": "Contract expiry notice",
                    "message": "Contract #42 expires next month.",
                }
            },
        )
        assert gated.status_code == 200
        body = gated.json()
        assert body["success"] is False
        assert body["requires_approval"] is True

        # Only ToolExecution audit entries were recorded; no side-effect AuditLog was emitted.
        assert len(fake_session.added) == 2
        assert all(isinstance(entry, ToolExecution) for entry in fake_session.added)
        statuses = [entry.status for entry in fake_session.added if isinstance(entry, ToolExecution)]
        assert statuses == ["succeeded", "requires_approval"]
