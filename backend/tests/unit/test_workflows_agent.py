"""Unit tests for the LangGraph WorkflowAgent state transitions and route RBAC."""

import json
import uuid
from collections import deque
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import cast

from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.chat import ChatMessage
from app.storage.local import LocalStorageBackend
from app.tools.base import ToolExecutionContext
from app.tools.builtins import default_tool_registry
from app.workflows.agent import WorkflowAgent
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider


class _FakeScalarList:
    def all(self) -> list[object]:
        return []


class _FakeAgentSession:
    def __init__(self) -> None:
        self.added: list[object] = []

    async def scalars(self, _stmt: object) -> _FakeScalarList:
        return _FakeScalarList()

    def add(self, entity: object) -> None:
        self.added.append(entity)

    async def flush(self) -> None:
        return None


def _make_agent(
    *,
    responses: list[str],
    role: OrganizationRole,
    settings: Settings,
    tmp_path: Path,
) -> tuple[WorkflowAgent, FakeLLMProvider, _FakeAgentSession]:
    queue: deque[str] = deque(responses)

    def _responder(_messages: Sequence[ChatMessage]) -> str:
        return queue.popleft()

    llm = FakeLLMProvider(responder=_responder)
    session = _FakeAgentSession()
    ctx = ToolExecutionContext(
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            role=role,
        ),
        session=cast(AsyncSession, session),
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=llm,
        storage=LocalStorageBackend(tmp_path / "agent_storage"),
        approved=False,
    )
    agent = WorkflowAgent(
        llm_provider=llm,
        tool_registry=default_tool_registry(),
        tool_context=ctx,
    )
    return agent, llm, session


async def test_agent_graph_executes_read_only_tool_and_completes(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    plan_1 = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "list_documents",
            "arguments": {"limit": 10},
            "rationale": "Check indexed documents first.",
        }
    )
    plan_2 = json.dumps(
        {
            "action": "finish",
            "final_answer": "There are currently 0 documents indexed.",
            "rationale": "Tool confirmed empty catalog.",
        }
    )
    agent, llm, _ = _make_agent(
        responses=[plan_1, plan_2],
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
    )

    outcome = await agent.run(goal="List our organization documents.", max_steps=4)

    assert outcome.status == "completed"
    assert outcome.current_step == 1
    assert outcome.final_answer == "There are currently 0 documents indexed."
    assert len(outcome.observations) == 1
    assert outcome.observations[0]["tool_name"] == "list_documents"
    assert outcome.observations[0]["status"] == "completed"
    assert outcome.total_tokens > 0
    assert len(llm.calls) == 2


async def test_agent_graph_pauses_on_high_impact_tool_without_side_effects(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    propose_ticket = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "create_compliance_ticket",
            "arguments": {
                "title": "Contract renewal",
                "summary": "Vendor contract expires in 30 days.",
                "priority": "high",
            },
            "rationale": "Escalating expiring vendor agreement.",
        }
    )
    agent, llm, session = _make_agent(
        responses=[propose_ticket],
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
    )

    outcome = await agent.run(goal="Open a renewal ticket for the expiring contract.")

    assert outcome.status == "awaiting_approval"
    assert outcome.current_step == 1
    assert outcome.pending_tool_name == "create_compliance_ticket"
    assert outcome.pending_tool_arguments["priority"] == "high"
    assert outcome.pending_rationale == "Escalating expiring vendor agreement."
    assert session.added == []
    assert len(llm.calls) == 1


async def test_agent_graph_enforces_max_steps_and_handles_plain_text_fallback(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    repeat_tool = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "list_documents",
            "arguments": {"limit": 5},
            "rationale": "Checking again.",
        }
    )
    agent, _, _ = _make_agent(
        responses=[repeat_tool, repeat_tool],
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
    )

    capped = await agent.run(goal="Keep listing documents.", max_steps=1)
    assert capped.status == "completed"
    assert capped.current_step == 1
    assert capped.final_answer is not None
    assert "Maximum workflow step limit" in capped.final_answer

    fallback_agent, _, _ = _make_agent(
        responses=["Plain text answer without JSON wrapper."],
        role=OrganizationRole.MEMBER,
        settings=test_settings,
        tmp_path=tmp_path,
    )
    fallback = await fallback_agent.run(goal="Summarize status.")
    assert fallback.status == "completed"
    assert fallback.final_answer == "Plain text answer without JSON wrapper."


async def test_workflow_and_approval_routes_enforce_rbac_permissions(app: FastAPI) -> None:
    approval_id = uuid.uuid4()
    org_id = uuid.uuid4()

    async def _noop_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, _FakeAgentSession())

    app.dependency_overrides[get_db_session] = _noop_session

    # Viewer cannot start workflows or view approvals.
    viewer_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.VIEWER,
    )

    async def _viewer() -> TenantContext:
        return viewer_ctx

    app.dependency_overrides[get_tenant_context] = _viewer
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        run_resp = await client.post(
            "/api/v1/workflows/runs",
            json={"goal": "Check policies"},
        )
        assert run_resp.status_code == 403

        approvals_resp = await client.get("/api/v1/approvals")
        assert approvals_resp.status_code == 403

    # Member cannot approve or reject HITL approval requests.
    member_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=org_id,
        role=OrganizationRole.MEMBER,
    )

    async def _member() -> TenantContext:
        return member_ctx

    app.dependency_overrides[get_tenant_context] = _member
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        approve_resp = await client.post(f"/api/v1/approvals/{approval_id}/approve")
        assert approve_resp.status_code == 403

        reject_resp = await client.post(f"/api/v1/approvals/{approval_id}/reject")
        assert reject_resp.status_code == 403
