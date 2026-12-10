"""Prometheus metrics registry for HTTP, RAG, LLM cost, tools, jobs, and workflows."""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)


class MetricsCollector:
    """Isolated Prometheus metrics registry bound to one FastAPI application instance."""

    def __init__(self) -> None:
        self._registry = CollectorRegistry()

        self.http_requests_total = Counter(
            "http_requests_total",
            "Total HTTP requests handled by the API.",
            ["method", "route", "status_class"],
            registry=self._registry,
        )
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency in seconds.",
            ["method", "route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self._registry,
        )
        self.rag_queries_total = Counter(
            "rag_queries_total",
            "Total RAG queries executed partitioned by grounding outcome.",
            ["outcome"],
            registry=self._registry,
        )
        self.rag_query_duration_seconds = Histogram(
            "rag_query_duration_seconds",
            "End-to-end RAG query latency in seconds.",
            ["outcome"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0),
            registry=self._registry,
        )
        self.rag_retrieved_chunks = Histogram(
            "rag_retrieved_chunks",
            "Number of chunks retrieved per RAG query.",
            buckets=(0, 1, 2, 3, 5, 8, 12, 20),
            registry=self._registry,
        )
        self.llm_tokens_total = Counter(
            "llm_tokens_total",
            "Total LLM and embedding tokens consumed.",
            ["model", "token_type"],
            registry=self._registry,
        )
        self.llm_estimated_cost_usd_total = Counter(
            "llm_estimated_cost_usd_total",
            "Cumulative estimated USD cost for AI operations.",
            ["operation"],
            registry=self._registry,
        )
        self.tool_executions_total = Counter(
            "tool_executions_total",
            "Total enterprise tool invocations partitioned by outcome.",
            ["tool_name", "outcome"],
            registry=self._registry,
        )
        self.workflow_runs_total = Counter(
            "workflow_runs_total",
            "Total agent workflow run transitions by final or paused status.",
            ["status"],
            registry=self._registry,
        )
        self.approval_decisions_total = Counter(
            "approval_decisions_total",
            "Total Human-in-the-Loop approval lifecycle events.",
            ["decision", "risk_level"],
            registry=self._registry,
        )
        self.background_jobs_total = Counter(
            "background_jobs_total",
            "Total asynchronous background job transitions.",
            ["job_type", "status"],
            registry=self._registry,
        )
        self.background_job_duration_seconds = Histogram(
            "background_job_duration_seconds",
            "Execution latency of asynchronous background jobs in seconds.",
            ["job_type", "status"],
            buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0, 180.0),
            registry=self._registry,
        )

    def _inc_tokens(self, *, model: str, kind: str, amount: int) -> None:
        if amount > 0:
            self.llm_tokens_total.labels(model, kind).inc(amount)

    def record_http_request(
        self,
        *,
        method: str,
        route: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Record request count and latency using bounded route templates."""
        status_class = f"{status_code // 100}xx"
        self.http_requests_total.labels(
            method=method.upper(),
            route=route,
            status_class=status_class,
        ).inc()
        self.http_request_duration_seconds.labels(
            method=method.upper(),
            route=route,
        ).observe(max(0.0, duration_seconds))

    def record_rag_query(
        self,
        *,
        grounded: bool,
        retrieved_count: int,
        duration_seconds: float,
        embedding_model: str,
        llm_model: str | None,
        embedding_tokens: int,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
    ) -> None:
        """Record RAG retrieval quality indicators, latency, tokens, and USD cost."""
        outcome = "grounded" if grounded else "insufficient_evidence"
        self.rag_queries_total.labels(outcome=outcome).inc()
        self.rag_query_duration_seconds.labels(outcome=outcome).observe(max(0.0, duration_seconds))
        self.rag_retrieved_chunks.observe(max(0, retrieved_count))

        self._inc_tokens(model=embedding_model, kind="embedding", amount=embedding_tokens)
        if llm_model:
            self._inc_tokens(model=llm_model, kind="prompt", amount=prompt_tokens)
            self._inc_tokens(model=llm_model, kind="completion", amount=completion_tokens)
        if estimated_cost_usd > 0:
            self.llm_estimated_cost_usd_total.labels(operation="rag").inc(estimated_cost_usd)

    def record_tool_execution(self, *, tool_name: str, outcome: str) -> None:
        """Record a tool execution attempt outcome."""
        self.tool_executions_total.labels(tool_name=tool_name, outcome=outcome).inc()

    def record_workflow_outcome(
        self,
        *,
        status: str,
        llm_model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Record workflow status transition and associated LLM usage."""
        self.workflow_runs_total.labels(status=status).inc()
        self._inc_tokens(model=llm_model, kind="prompt", amount=prompt_tokens)
        self._inc_tokens(model=llm_model, kind="completion", amount=completion_tokens)
        if estimated_cost_usd > 0:
            self.llm_estimated_cost_usd_total.labels(operation="workflow").inc(estimated_cost_usd)

    def record_approval_event(self, *, decision: str, risk_level: str) -> None:
        """Record a HITL approval request, approval, or rejection event."""
        self.approval_decisions_total.labels(
            decision=decision,
            risk_level=risk_level,
        ).inc()

    def record_background_job(
        self,
        *,
        job_type: str,
        status: str,
        duration_seconds: float | None = None,
    ) -> None:
        """Record asynchronous background job lifecycle transitions and optional duration."""
        self.background_jobs_total.labels(job_type=job_type, status=status).inc()
        if duration_seconds is not None:
            self.background_job_duration_seconds.labels(
                job_type=job_type,
                status=status,
            ).observe(max(0.0, duration_seconds))

    def render(self) -> tuple[bytes, str]:
        """Serialize current metrics in Prometheus text exposition format."""
        return generate_latest(self._registry), CONTENT_TYPE_LATEST
