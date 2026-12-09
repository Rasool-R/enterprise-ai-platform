"""HTTP request context, correlation ID, structured access logging, and Prometheus timing."""

import re
import time
import uuid

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.logging import reset_request_id, set_request_id
from app.core.metrics import MetricsCollector

logger = structlog.get_logger("app.http")

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_request_id(header_value: str | None) -> str:
    if header_value and _SAFE_REQUEST_ID_RE.match(header_value):
        return header_value
    return str(uuid.uuid4())


def _resolve_route_label(request: Request) -> str:
    route = request.scope.get("route")
    path_template = getattr(route, "path", None)
    if isinstance(path_template, str) and path_template:
        return path_template
    return "unmatched"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach correlation IDs, structured access logs, and Prometheus HTTP metrics."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        token = set_request_id(request_id)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_seconds = time.perf_counter() - started
            route_label = _resolve_route_label(request)
            metrics = getattr(request.app.state, "metrics", None)
            if isinstance(metrics, MetricsCollector) and route_label != "/metrics":
                metrics.record_http_request(
                    method=request.method,
                    route=route_label,
                    status_code=status_code,
                    duration_seconds=duration_seconds,
                )
            logger.info(
                "http_request_completed",
                status_code=status_code,
                route=route_label,
                duration_ms=round(duration_seconds * 1000.0, 2),
            )
            structlog.contextvars.clear_contextvars()
            reset_request_id(token)
