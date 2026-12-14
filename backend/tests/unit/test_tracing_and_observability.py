"""Unit tests for LLM tracing redaction, Langfuse/LangSmith adapters, and Grafana provisioning."""

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import httpx
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.core.tracing import (
    CompositeTracer,
    LangfuseTracer,
    LangSmithTracer,
    NoOpTracer,
    TraceEvent,
    build_tracer,
    redact_text,
    redact_trace_payload,
)
from app.db.tenant import TenantContext
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GRAFANA_DASHBOARD_PATH = _REPO_ROOT / "infra" / "grafana" / "dashboards" / "platform_overview.json"


class _RecordingTracer:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    @property
    def provider_name(self) -> str:
        return "recording"

    async def emit(self, event: TraceEvent) -> bool:
        self.events.append(event)
        return True

    async def close(self) -> None:
        return None


class _NoopSession:
    def add(self, _entity: object) -> None:
        return None

    async def commit(self) -> None:
        return None


class _StaticRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def retrieve(
        self,
        *,
        query_vector: Sequence[float],
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        top_k: int,
        min_score: float,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedChunk]:
        _ = (query_vector, embedding_model, embedding_version, embedding_dim, min_score)
        _ = document_ids
        return list(self._chunks[:top_k])


def test_redaction_strips_evidence_blocks_and_secrets_while_preserving_token_counts() -> None:
    raw = (
        'Prompt with <evidence><source id="1">CONFIDENTIAL SALARY 250000</source></evidence> '
        "and Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig plus key sk_live_1234567890abcdef."
    )
    cleaned = redact_text(raw)
    assert "CONFIDENTIAL SALARY" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert "sk_live_1234567890abcdef" not in cleaned
    assert "[REDACTED_DOCUMENT_EVIDENCE]" in cleaned

    payload = {
        "prompt_tokens": 120,
        "total_tokens": 160,
        "api_key": "sk_secret_value_123456",
        "document_content": "Secret contract clause text",
        "excerpt": "Verbatim excerpt from PDF",
        "nested": {"authorization": "Bearer abcdef123456", "safe": "ok"},
    }
    redacted = redact_trace_payload(payload, redact_content=True)
    assert redacted["prompt_tokens"] == 120
    assert redacted["total_tokens"] == 160
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["document_content"] == "[REDACTED_DOCUMENT_CONTENT]"
    assert redacted["excerpt"] == "[REDACTED_DOCUMENT_CONTENT]"
    assert redacted["nested"]["authorization"] == "[REDACTED]"
    assert redacted["nested"]["safe"] == "ok"


async def test_langfuse_tracer_posts_redacted_batch_and_fails_safely() -> None:
    captured: list[tuple[str, str, dict[str, object]]] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (
                request.url.path,
                request.headers.get("Authorization", ""),
                json.loads(request.content),
            )
        )
        return httpx.Response(207, json={"successes": [{"id": "1"}]})

    tracer = LangfuseTracer(
        base_url="http://langfuse.local:3000",
        public_key="pk_lf_123",
        secret_key="sk_lf_456",
        redact_content=True,
        transport=httpx.MockTransport(_ok_handler),
    )
    event = TraceEvent.from_duration(
        name="rag.query",
        latency_ms=45.0,
        organization_id="org-1",
        user_id="user-1",
        input_data={"evidence_text": "Top secret document contents", "mode": "hybrid"},
        output_data={"grounded": True},
        metadata={"prompt_id": "rag_grounded_qa", "prompt_version": "1.0.0"},
        model="gpt-4o-mini",
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        estimated_cost_usd=0.000039,
    )
    ok = await tracer.emit(event)
    await tracer.close()

    assert ok is True
    assert len(captured) == 1
    path, auth_header, body = captured[0]
    assert path == "/api/public/ingestion"
    assert auth_header.startswith("Basic ")
    serialized = json.dumps(body)
    assert "Top secret document contents" not in serialized
    assert "[REDACTED_DOCUMENT_CONTENT]" in serialized
    assert "rag_grounded_qa" in serialized
    assert len(body["batch"]) == 2  # type: ignore[arg-type]

    # Network/server failure never raises to callers.
    def _fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    failing = LangfuseTracer(
        base_url="http://langfuse.local:3000",
        public_key="pk",
        secret_key="sk",
        transport=httpx.MockTransport(_fail_handler),
    )
    assert await failing.emit(event) is False
    await failing.close()


async def test_langsmith_tracer_enforces_mandatory_redaction_and_api_key_header() -> None:
    captured: list[tuple[str, str, dict[str, object]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (
                request.url.path,
                request.headers.get("x-api-key", ""),
                json.loads(request.content),
            )
        )
        return httpx.Response(202, json={"status": "accepted"})

    tracer = LangSmithTracer(
        api_url="https://api.smith.example.test",
        api_key="lsv2_test_key_1234567890",
        project_name="enterprise-ai-test",
        transport=httpx.MockTransport(_handler),
    )
    event = TraceEvent.from_duration(
        name="rag.query",
        latency_ms=22.5,
        input_data={
            "document_content": "Private NDA clauses",
            "snippet": "<evidence>Confidential M&A plan</evidence>",
        },
        output_data={"grounded": True},
        model="gpt-4o-mini",
        prompt_tokens=80,
        completion_tokens=20,
        total_tokens=100,
    )
    assert await tracer.emit(event) is True
    await tracer.close()

    assert len(captured) == 1
    path, key_header, body = captured[0]
    assert path == "/runs"
    assert key_header == "lsv2_test_key_1234567890"
    assert body["session_name"] == "enterprise-ai-test"
    serialized = json.dumps(body)
    assert "Private NDA clauses" not in serialized
    assert "Confidential M&A plan" not in serialized


async def test_build_tracer_defaults_off_and_supports_langfuse_plus_optional_langsmith() -> None:
    default_tracer = build_tracer(Settings(environment="test"))
    assert isinstance(default_tracer, NoOpTracer)

    langfuse_only = build_tracer(
        Settings(
            environment="test",
            tracing_enabled=True,
            tracing_provider="langfuse",
            langfuse_public_key="pk_123",
            langfuse_secret_key="sk_456",
        )
    )
    assert isinstance(langfuse_only, LangfuseTracer)
    await langfuse_only.close()

    both = build_tracer(
        Settings(
            environment="test",
            tracing_enabled=True,
            tracing_provider="langfuse",
            langfuse_public_key="pk_123",
            langfuse_secret_key="sk_456",
            tracing_langsmith_enabled=True,
            langsmith_api_key="lsv2_key_1234567890",
        )
    )
    assert isinstance(both, CompositeTracer)
    assert both.provider_name == "langfuse+langsmith"
    await both.close()


async def test_rag_service_emits_redacted_trace_with_prompt_and_cost_metadata(
    test_settings: Settings,
) -> None:
    tracer = _RecordingTracer()
    chunk = RetrievedChunk(
        document_id=uuid.uuid4(),
        filename="secret_hr.pdf",
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        content="STRICTLY CONFIDENTIAL EXECUTIVE PAY 999000 USD.",
        page_number=1,
        section_title="Compensation",
        char_start=0,
        char_end=47,
        score=0.96,
    )
    service = RagService(
        session=cast(AsyncSession, _NoopSession()),
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            role=OrganizationRole.VIEWER,
        ),
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=FakeLLMProvider(response_text="Annual allowance is confirmed [1]."),
        retriever=_StaticRetriever([chunk]),
        tracer=tracer,
    )

    resp = await service.query(RagQueryRequest(query="What is the allowance?"))
    assert resp.grounded is True
    assert len(tracer.events) == 1

    emitted = tracer.events[0]
    assert emitted.name == "rag.query"
    assert emitted.metadata["prompt_id"] == "rag_grounded_qa"
    assert emitted.metadata["prompt_version"] == "1.0.0"
    assert emitted.total_tokens > 0
    assert emitted.estimated_cost_usd > 0.0
    serialized = json.dumps({"in": emitted.input_data, "out": emitted.output_data, "meta": emitted.metadata})
    assert "CONFIDENTIAL EXECUTIVE PAY" not in serialized
    assert "secret_hr.pdf" not in serialized


def test_grafana_dashboard_json_matches_exposed_prometheus_metrics() -> None:
    dashboard = json.loads(_GRAFANA_DASHBOARD_PATH.read_text(encoding="utf-8"))
    assert dashboard["uid"] == "enterprise-ai-overview"
    assert len(dashboard["panels"]) >= 8

    collector = MetricsCollector()
    collector.record_http_request(method="GET", route="/health", status_code=200, duration_seconds=0.01)
    collector.record_rag_query(
        grounded=True,
        retrieved_count=3,
        duration_seconds=0.2,
        embedding_model="e1",
        llm_model="m1",
        embedding_tokens=10,
        prompt_tokens=20,
        completion_tokens=10,
        estimated_cost_usd=0.0001,
    )
    collector.record_tool_execution(tool_name="list_documents", outcome="succeeded")
    collector.record_workflow_outcome(status="completed", llm_model="m1")
    collector.record_approval_event(decision="approved", risk_level="high_impact")
    collector.record_background_job(job_type="document_ingestion", status="succeeded")

    metrics_text = collector.render()[0].decode("utf-8")
    dashboard_text = json.dumps(dashboard)

    for expected_metric in (
        "http_requests_total",
        "http_request_duration_seconds_bucket",
        "rag_queries_total",
        "rag_query_duration_seconds_bucket",
        "llm_tokens_total",
        "llm_estimated_cost_usd_total",
        "tool_executions_total",
        "workflow_runs_total",
        "approval_decisions_total",
        "background_jobs_total",
    ):
        assert expected_metric in dashboard_text
        assert expected_metric in metrics_text
