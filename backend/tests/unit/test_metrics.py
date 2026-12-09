"""Unit and API tests for Prometheus metrics collection and exposition."""

import uuid
from collections.abc import Sequence
from typing import cast

from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.db.tenant import TenantContext
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider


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
        _ = (query_vector, embedding_model, embedding_version, embedding_dim, top_k, min_score)
        _ = document_ids
        return list(self._chunks)


async def test_metrics_endpoint_records_http_requests_with_bounded_route_labels(
    client: AsyncClient,
) -> None:
    ok_resp = await client.get("/health")
    assert ok_resp.status_code == 200

    missing_resp = await client.get("/does-not-exist/random-id-12345")
    assert missing_resp.status_code == 404

    metrics_resp = await client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]

    body = metrics_resp.text
    assert 'http_requests_total{method="GET",route="/health",status_class="2xx"} 1.0' in body
    assert 'http_requests_total{method="GET",route="unmatched",status_class="4xx"} 1.0' in body
    assert "random-id-12345" not in body
    assert "http_request_duration_seconds_count" in body


async def test_rag_service_records_prometheus_metrics_without_content_leakage(
    test_settings: Settings,
) -> None:
    metrics = MetricsCollector()
    tenant = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )
    chunk = RetrievedChunk(
        document_id=uuid.uuid4(),
        filename="confidential_hr.pdf",
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        content="Secret annual leave allowance is 20 days.",
        page_number=1,
        section_title="Leave",
        char_start=0,
        char_end=41,
        score=0.95,
    )

    service = RagService(
        session=cast(AsyncSession, _NoopSession()),
        tenant=tenant,
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        llm_provider=FakeLLMProvider(response_text="Annual leave is 20 days [1]."),
        retriever=_StaticRetriever([chunk]),
        metrics=metrics,
    )
    await service.query(RagQueryRequest(query="What is the secret annual leave allowance?"))

    rendered_bytes, _ = metrics.render()
    rendered = rendered_bytes.decode("utf-8")
    assert 'rag_queries_total{outcome="grounded"} 1.0' in rendered
    assert 'llm_tokens_total{model="test-llm-model",token_type="prompt"}' in rendered
    assert 'llm_tokens_total{model="test-multilingual-embed",token_type="embedding"}' in rendered
    assert 'llm_estimated_cost_usd_total{operation="rag"}' in rendered
    assert "confidential_hr.pdf" not in rendered
    assert "Secret annual leave" not in rendered


def test_metrics_collector_records_tools_workflows_and_approvals() -> None:
    metrics = MetricsCollector()
    metrics.record_tool_execution(tool_name="create_compliance_ticket", outcome="requires_approval")
    metrics.record_approval_event(decision="requested", risk_level="high_impact")
    metrics.record_approval_event(decision="approved", risk_level="high_impact")
    metrics.record_workflow_outcome(
        status="completed",
        llm_model="gpt-4o-mini",
        prompt_tokens=200,
        completion_tokens=80,
        estimated_cost_usd=0.000078,
    )

    rendered_bytes, _ = metrics.render()
    rendered = rendered_bytes.decode("utf-8")
    assert (
        'tool_executions_total{outcome="requires_approval",'
        'tool_name="create_compliance_ticket"} 1.0' in rendered
    )
    assert 'approval_decisions_total{decision="approved",risk_level="high_impact"} 1.0' in rendered
    assert 'workflow_runs_total{status="completed"} 1.0' in rendered
    assert 'llm_estimated_cost_usd_total{operation="workflow"} 7.8e-05' in rendered
