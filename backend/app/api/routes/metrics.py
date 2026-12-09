"""Prometheus metrics scrape endpoint."""

from fastapi import APIRouter, Request, Response

from app.core.metrics import MetricsCollector

router = APIRouter(tags=["system"])


@router.get(
    "/metrics",
    include_in_schema=False,
    summary="Prometheus metrics exposition endpoint",
)
async def prometheus_metrics(request: Request) -> Response:
    """Expose application, RAG, LLM usage, tool, and workflow metrics."""
    metrics: MetricsCollector = request.app.state.metrics
    payload, content_type = metrics.render()
    return Response(content=payload, media_type=content_type)
