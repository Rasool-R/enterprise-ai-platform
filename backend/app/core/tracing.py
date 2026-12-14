"""Redacted LLM tracing adapters for self-hosted Langfuse and optional LangSmith."""

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, Self

import httpx
import structlog

from app.core.config import Settings

logger = structlog.get_logger("app.tracing")

_EVIDENCE_BLOCK_RE = re.compile(r"<evidence>.*?</evidence>", re.DOTALL | re.IGNORECASE)
_SOURCE_BLOCK_RE = re.compile(r"<source\b[^>]*>.*?</source>", re.DOTALL | re.IGNORECASE)
_CONTEXT_BLOCK_RE = re.compile(
    r"<conversation_(?:context|history)>.*?</conversation_(?:context|history)>",
    re.DOTALL | re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{8,}")
_API_KEY_RE = re.compile(r"\b(?:sk|pk|lf|lsv2)_[A-Za-z0-9_\-]{12,}\b")

_CREDENTIAL_KEY_MARKERS: tuple[str, ...] = (
    "password",
    "secret",
    "api_key",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_token",
    "refresh_token",
    "auth_token",
    "jwt",
)

_DOCUMENT_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "document_content",
        "raw_text",
        "chunk_content",
        "chunks",
        "evidence",
        "evidence_text",
        "excerpt",
        "source_text",
        "file_bytes",
        "body",
        "message",
    }
)

_REDACTED_CREDENTIAL = "[REDACTED]"
_REDACTED_CONTENT = "[REDACTED_DOCUMENT_CONTENT]"
_MAX_TRACE_STR_CHARS = 256


def redact_text(value: str, *, max_chars: int = _MAX_TRACE_STR_CHARS) -> str:
    """Strip embedded document evidence blocks, credentials, and long raw excerpts."""
    cleaned = _EVIDENCE_BLOCK_RE.sub("[REDACTED_DOCUMENT_EVIDENCE]", value)
    cleaned = _SOURCE_BLOCK_RE.sub("[REDACTED_DOCUMENT_SOURCE]", cleaned)
    cleaned = _CONTEXT_BLOCK_RE.sub("[REDACTED_CONVERSATION_CONTEXT]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _API_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    if len(cleaned) > max_chars:
        return f"{cleaned[: max_chars - 3].rstrip()}..."
    return cleaned


def _is_credential_key(key: str, value: Any) -> bool:
    lowered = key.lower()
    if isinstance(value, int | float) and not isinstance(value, bool):
        return False
    return any(marker in lowered for marker in _CREDENTIAL_KEY_MARKERS)


def redact_trace_payload(data: Any, *, redact_content: bool = True) -> Any:
    """Recursively redact secrets and optional document content from trace payloads."""
    if isinstance(data, dict):
        sanitized: dict[str, Any] = {}
        for raw_key, val in data.items():
            key = str(raw_key)
            if _is_credential_key(key, val):
                sanitized[key] = _REDACTED_CREDENTIAL
            elif redact_content and key.lower() in _DOCUMENT_CONTENT_KEYS:
                sanitized[key] = _REDACTED_CONTENT
            else:
                sanitized[key] = redact_trace_payload(val, redact_content=redact_content)
        return sanitized

    if isinstance(data, list):
        return [redact_trace_payload(item, redact_content=redact_content) for item in data[:25]]

    if isinstance(data, tuple):
        return [redact_trace_payload(item, redact_content=redact_content) for item in data[:25]]

    if isinstance(data, str):
        return redact_text(data) if redact_content else _API_KEY_RE.sub("[REDACTED_KEY]", data)

    if isinstance(data, int | float | bool) or data is None:
        return data

    return redact_text(str(data)) if redact_content else str(data)


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """Structured telemetry span emitted for RAG queries, workflows, and approvals."""

    name: str
    trace_id: str
    organization_id: str | None = None
    user_id: str | None = None
    input_data: dict[str, Any] = field(default_factory=dict)
    output_data: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    status: str = "ok"
    error: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    ended_at: datetime = field(default_factory=lambda: datetime.now(tz=UTC))

    @classmethod
    def from_duration(
        cls,
        *,
        name: str,
        latency_ms: float,
        trace_id: str | None = None,
        organization_id: str | None = None,
        user_id: str | None = None,
        input_data: dict[str, Any] | None = None,
        output_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        status: str = "ok",
        error: str | None = None,
    ) -> Self:
        """Create a TraceEvent deriving start/end timestamps from measured latency_ms."""
        ended = datetime.now(tz=UTC)
        started = ended - timedelta(milliseconds=max(0.0, latency_ms))
        return cls(
            name=name,
            trace_id=trace_id or str(uuid.uuid4()),
            organization_id=organization_id,
            user_id=user_id,
            input_data=dict(input_data or {}),
            output_data=dict(output_data or {}),
            metadata=dict(metadata or {}),
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost_usd,
            latency_ms=round(max(0.0, latency_ms), 2),
            status=status,
            error=error,
            started_at=started,
            ended_at=ended,
        )


class LLMTracer(Protocol):
    """Interface implemented by observability tracing backends."""

    @property
    def provider_name(self) -> str: ...

    async def emit(self, event: TraceEvent) -> bool:
        """Export one trace event without raising on transient backend failures."""
        ...

    async def close(self) -> None:
        """Release underlying HTTP pools or resources."""
        ...


class NoOpTracer:
    """Zero-overhead tracer used when tracing is disabled or unconfigured."""

    @property
    def provider_name(self) -> str:
        return "none"

    async def emit(self, event: TraceEvent) -> bool:
        _ = event
        return True

    async def close(self) -> None:
        return None


class LangfuseTracer:
    """Self-hosted Langfuse ingestion API adapter with automatic redaction."""

    def __init__(
        self,
        *,
        base_url: str,
        public_key: str,
        secret_key: str,
        redact_content: bool = True,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._public_key = public_key
        self._secret_key = secret_key
        self._redact_content = redact_content
        self._timeout_seconds = timeout_seconds
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            auth=(public_key, secret_key),
            transport=transport,
        )

    @property
    def provider_name(self) -> str:
        return "langfuse"

    async def emit(self, event: TraceEvent) -> bool:
        now_iso = event.ended_at.isoformat()
        safe_input = redact_trace_payload(event.input_data, redact_content=self._redact_content)
        safe_output = redact_trace_payload(event.output_data, redact_content=self._redact_content)
        safe_meta = redact_trace_payload(
            {
                **event.metadata,
                "organization_id": event.organization_id,
                "status": event.status,
                "latency_ms": event.latency_ms,
                "estimated_cost_usd": event.estimated_cost_usd,
                "content_redacted": self._redact_content,
            },
            redact_content=self._redact_content,
        )

        batch: list[dict[str, Any]] = [
            {
                "id": str(uuid.uuid4()),
                "timestamp": now_iso,
                "type": "trace-create",
                "body": {
                    "id": event.trace_id,
                    "name": event.name,
                    "userId": event.user_id,
                    "sessionId": event.organization_id,
                    "input": safe_input,
                    "output": safe_output,
                    "metadata": safe_meta,
                },
            }
        ]

        if event.model is not None or event.total_tokens > 0:
            batch.append(
                {
                    "id": str(uuid.uuid4()),
                    "timestamp": now_iso,
                    "type": "generation-create",
                    "body": {
                        "id": str(uuid.uuid4()),
                        "traceId": event.trace_id,
                        "name": f"{event.name}.llm",
                        "model": event.model or "unknown",
                        "startTime": event.started_at.isoformat(),
                        "endTime": now_iso,
                        "input": safe_input,
                        "output": safe_output,
                        "metadata": safe_meta,
                        "usage": {
                            "input": event.prompt_tokens,
                            "output": event.completion_tokens,
                            "total": event.total_tokens,
                            "totalCost": event.estimated_cost_usd,
                        },
                        "level": "ERROR" if event.error else "DEFAULT",
                        "statusMessage": redact_text(event.error) if event.error else None,
                    },
                }
            )

        try:
            response = await self._client.post(
                f"{self._base_url}/api/public/ingestion",
                json={"batch": batch},
            )
            if response.status_code >= 400:
                logger.warning(
                    "tracing_export_failed",
                    provider="langfuse",
                    status_code=response.status_code,
                )
                return False
            return True
        except Exception as exc:
            logger.warning(
                "tracing_export_failed",
                provider="langfuse",
                error_type=type(exc).__name__,
            )
            return False

    async def close(self) -> None:
        await self._client.aclose()


class LangSmithTracer:
    """Optional LangSmith HTTP adapter (off by default) with mandatory document redaction."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        project_name: str,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._project_name = project_name
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
            },
            transport=transport,
        )

    @property
    def provider_name(self) -> str:
        return "langsmith"

    async def emit(self, event: TraceEvent) -> bool:
        # Document content redaction is always enforced for external LangSmith exports.
        safe_input = redact_trace_payload(event.input_data, redact_content=True)
        safe_output = redact_trace_payload(event.output_data, redact_content=True)
        safe_meta = redact_trace_payload(
            {
                **event.metadata,
                "organization_id": event.organization_id,
                "status": event.status,
                "model": event.model,
                "latency_ms": event.latency_ms,
                "estimated_cost_usd": event.estimated_cost_usd,
                "content_redacted": True,
            },
            redact_content=True,
        )

        payload: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "name": event.name,
            "run_type": "llm" if event.model is not None else "chain",
            "session_name": self._project_name,
            "start_time": event.started_at.isoformat(),
            "end_time": event.ended_at.isoformat(),
            "inputs": safe_input,
            "outputs": safe_output,
            "error": redact_text(event.error) if event.error else None,
            "extra": {
                "metadata": safe_meta,
                "usage_metadata": {
                    "input_tokens": event.prompt_tokens,
                    "output_tokens": event.completion_tokens,
                    "total_tokens": event.total_tokens,
                    "estimated_cost_usd": event.estimated_cost_usd,
                },
            },
        }

        try:
            response = await self._client.post(f"{self._api_url}/runs", json=payload)
            if response.status_code >= 400:
                logger.warning(
                    "tracing_export_failed",
                    provider="langsmith",
                    status_code=response.status_code,
                )
                return False
            return True
        except Exception as exc:
            logger.warning(
                "tracing_export_failed",
                provider="langsmith",
                error_type=type(exc).__name__,
            )
            return False

    async def close(self) -> None:
        await self._client.aclose()


class CompositeTracer:
    """Fans out trace events across multiple configured observability adapters."""

    def __init__(self, tracers: Sequence[LLMTracer]) -> None:
        self._tracers = tuple(tracers)

    @property
    def provider_name(self) -> str:
        return "+".join(t.provider_name for t in self._tracers)

    async def emit(self, event: TraceEvent) -> bool:
        results = [await tracer.emit(event) for tracer in self._tracers]
        return all(results)

    async def close(self) -> None:
        for tracer in self._tracers:
            await tracer.close()


def build_tracer(settings: Settings) -> LLMTracer:
    """Build the configured tracer: Langfuse by default when enabled, LangSmith opt-in."""
    adapters: list[LLMTracer] = []

    if (
        settings.tracing_enabled
        and settings.tracing_provider == "langfuse"
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    ):
        adapters.append(
            LangfuseTracer(
                base_url=settings.langfuse_base_url,
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                redact_content=settings.tracing_redact_content,
                timeout_seconds=settings.tracing_timeout_seconds,
            )
        )

    if settings.tracing_langsmith_enabled and settings.langsmith_api_key:
        adapters.append(
            LangSmithTracer(
                api_url=settings.langsmith_api_url,
                api_key=settings.langsmith_api_key,
                project_name=settings.langsmith_project,
                timeout_seconds=settings.tracing_timeout_seconds,
            )
        )

    if not adapters:
        return NoOpTracer()
    if len(adapters) == 1:
        return adapters[0]
    return CompositeTracer(adapters)
