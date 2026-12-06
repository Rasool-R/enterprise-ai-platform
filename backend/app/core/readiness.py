"""Dependency readiness checks for PostgreSQL (with pgvector) and Redis."""

import asyncio
import time
from typing import Literal, Protocol

import psycopg
import redis
import structlog
from pydantic import BaseModel

logger = structlog.get_logger("app.readiness")


class DependencyCheck(BaseModel):
    """Health state of an individual backing dependency."""

    status: Literal["ok", "error"]
    latency_ms: float
    detail: str | None = None


class ReadinessReport(BaseModel):
    """Aggregated readiness state across all required backing services."""

    status: Literal["ready", "not_ready"]
    checks: dict[str, DependencyCheck]

    @property
    def is_ready(self) -> bool:
        return self.status == "ready"


class ReadinessChecker(Protocol):
    """Callable protocol for evaluating service readiness."""

    async def __call__(self) -> ReadinessReport: ...


def _to_psycopg_dsn(database_url: str) -> str:
    if database_url.startswith("postgresql+psycopg://"):
        return database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    return database_url


def _check_postgres_sync(database_url: str, timeout_seconds: float) -> DependencyCheck:
    start = time.perf_counter()
    conninfo = _to_psycopg_dsn(database_url)
    connect_timeout = max(1, int(round(timeout_seconds)))
    try:
        with (
            psycopg.connect(conninfo, connect_timeout=connect_timeout) as conn,
            conn.cursor() as cur,
        ):
            cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            has_pgvector = cur.fetchone() is not None
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.warning(
            "postgres_readiness_failed",
            error_type=type(exc).__name__,
            latency_ms=latency_ms,
        )
        return DependencyCheck(
            status="error",
            latency_ms=latency_ms,
            detail="Database connection failed.",
        )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    if not has_pgvector:
        logger.warning("postgres_pgvector_missing", latency_ms=latency_ms)
        return DependencyCheck(
            status="error",
            latency_ms=latency_ms,
            detail="pgvector extension is not installed.",
        )

    return DependencyCheck(
        status="ok",
        latency_ms=latency_ms,
        detail="pgvector enabled",
    )


def _check_redis_sync(redis_url: str, timeout_seconds: float) -> DependencyCheck:
    start = time.perf_counter()
    client = redis.Redis.from_url(
        redis_url,
        socket_connect_timeout=timeout_seconds,
        socket_timeout=timeout_seconds,
    )
    try:
        pong = bool(client.ping())
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.warning(
            "redis_readiness_failed",
            error_type=type(exc).__name__,
            latency_ms=latency_ms,
        )
        return DependencyCheck(
            status="error",
            latency_ms=latency_ms,
            detail="Redis connection failed.",
        )
    finally:
        # redis-py 5.2.1 ships py.typed but omits a return annotation on close().
        client.close()  # type: ignore[no-untyped-call]

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    if not pong:
        return DependencyCheck(
            status="error",
            latency_ms=latency_ms,
            detail="Redis ping returned false.",
        )

    return DependencyCheck(status="ok", latency_ms=latency_ms)


class DefaultReadinessChecker:
    """Verify connectivity to PostgreSQL (with pgvector) and Redis."""

    def __init__(
        self,
        *,
        database_url: str,
        redis_url: str,
        timeout_seconds: float = 2.0,
    ) -> None:
        self._database_url = database_url
        self._redis_url = redis_url
        self._timeout_seconds = timeout_seconds

    async def __call__(self) -> ReadinessReport:
        postgres_check, redis_check = await asyncio.gather(
            asyncio.to_thread(
                _check_postgres_sync,
                self._database_url,
                self._timeout_seconds,
            ),
            asyncio.to_thread(
                _check_redis_sync,
                self._redis_url,
                self._timeout_seconds,
            ),
        )
        checks = {
            "postgres": postgres_check,
            "redis": redis_check,
        }
        overall: Literal["ready", "not_ready"] = (
            "ready" if all(c.status == "ok" for c in checks.values()) else "not_ready"
        )
        return ReadinessReport(status=overall, checks=checks)
