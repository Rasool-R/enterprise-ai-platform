"""Tiered Redis-backed and in-memory HTTP rate limiting with tenant/user key isolation."""

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol, cast

import jwt
import redis.asyncio as redis_async
import structlog
from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.config import Settings

logger = structlog.get_logger("app.rate_limit")

_EXEMPT_PATHS: frozenset[str] = frozenset({"/health", "/ready", "/metrics"})

# Atomic fixed-window counter script returning {current_count, ttl_seconds}.
_LUA_FIXED_WINDOW = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    ttl = tonumber(ARGV[1])
    redis.call('EXPIRE', KEYS[1], ttl)
end
return {current, ttl}
"""


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Decision and standard header metadata returned by a rate limiter."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int


class RateLimiter(Protocol):
    """Interface implemented by Redis and in-memory rate limit backends."""

    async def check(
        self,
        *,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitResult:
        """Consume one unit for key within window_seconds and return allowance status."""
        ...

    async def clear_prefix(self, prefix: str) -> int:
        """Delete cached rate-limit keys matching prefix; returns deleted count."""
        ...

    async def close(self) -> None:
        """Release any underlying network connections."""
        ...


class InMemoryRateLimiter:
    """Fixed-window in-memory rate limiter for local development and isolated tests."""

    def __init__(self) -> None:
        self._buckets: dict[str, tuple[int, float]] = {}

    async def check(
        self,
        *,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitResult:
        now = time.monotonic()
        entry = self._buckets.get(key)
        if entry is None or entry[1] <= now:
            expires_at = now + float(window_seconds)
            count = 1
        else:
            count = entry[0] + 1
            expires_at = entry[1]

        self._buckets[key] = (count, expires_at)
        remaining = max(0, limit - count)
        reset_after = max(1, math.ceil(expires_at - now))
        return RateLimitResult(
            allowed=count <= limit,
            limit=limit,
            remaining=remaining,
            reset_after_seconds=reset_after,
        )

    async def clear_prefix(self, prefix: str) -> int:
        matching = [key for key in self._buckets if prefix in key]
        for key in matching:
            self._buckets.pop(key, None)
        return len(matching)

    async def close(self) -> None:
        self._buckets.clear()


class RedisRateLimiter:
    """Atomic Redis-backed fixed-window rate limiter with configurable failure behavior."""

    def __init__(
        self,
        *,
        redis_url: str,
        fail_open: bool = True,
        client: Any | None = None,
    ) -> None:
        self._redis_url = redis_url
        self._fail_open = fail_open
        self._client: Any = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = cast(Any, redis_async).from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
        return self._client

    async def check(
        self,
        *,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitResult:
        try:
            client = self._get_client()
            raw_result = await client.eval(_LUA_FIXED_WINDOW, 1, key, window_seconds)
            count = int(raw_result[0])
            ttl = max(1, int(raw_result[1]))
            return RateLimitResult(
                allowed=count <= limit,
                limit=limit,
                remaining=max(0, limit - count),
                reset_after_seconds=ttl,
            )
        except Exception as exc:
            logger.warning(
                "rate_limit_backend_unavailable",
                error_type=type(exc).__name__,
                fail_open=self._fail_open,
            )
            return RateLimitResult(
                allowed=self._fail_open,
                limit=limit,
                remaining=limit if self._fail_open else 0,
                reset_after_seconds=window_seconds,
            )

    async def clear_prefix(self, prefix: str) -> int:
        try:
            client = self._get_client()
            deleted = 0
            async for key in client.scan_iter(match=f"*{prefix}*"):
                deleted += int(await client.delete(key))
            return deleted
        except Exception as exc:
            logger.warning(
                "rate_limit_clear_failed",
                error_type=type(exc).__name__,
            )
            return 0

    async def close(self) -> None:
        if self._client is not None:
            close_fn = getattr(self._client, "aclose", None) or getattr(self._client, "close", None)
            if close_fn is not None:
                await close_fn()
            self._client = None


def build_rate_limiter(settings: Settings) -> RateLimiter:
    """Instantiate the configured rate limiter backend."""
    if settings.rate_limit_backend == "memory":
        return InMemoryRateLimiter()
    return RedisRateLimiter(
        redis_url=settings.redis_url,
        fail_open=settings.rate_limit_fail_open,
    )


def classify_rate_limit_tier(path: str, settings: Settings) -> tuple[str, int]:
    """Map an API path to its rate-limit tier name and per-window allowance."""
    prefix = settings.api_v1_prefix
    if path.startswith(f"{prefix}/auth"):
        return "auth", settings.rate_limit_auth_per_window

    ai_prefixes = (
        f"{prefix}/rag",
        f"{prefix}/conversations",
        f"{prefix}/workflows",
        f"{prefix}/analysis",
    )
    if path.startswith(ai_prefixes):
        return "ai", settings.rate_limit_ai_per_window

    return "default", settings.rate_limit_default_per_window


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        first_hop = forwarded.split(",")[0].strip()
        if first_hop:
            return first_hop[:64]
    if request.client is not None and request.client.host:
        return str(request.client.host)[:64]
    return "unknown"


def _resolve_actor_key(request: Request, *, tier: str, settings: Settings) -> str:
    client_ip = _extract_client_ip(request)
    if tier == "auth":
        return f"ip:{client_ip}"

    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        raw_credential = auth_header[7:].strip()
        if raw_credential:
            try:
                claims = jwt.decode(
                    raw_credential,
                    settings.jwt_secret_key,
                    algorithms=[settings.jwt_algorithm],
                )
                if isinstance(claims, dict):
                    org_id = claims.get("org_id") or claims.get("organization_id")
                    sub = claims.get("sub")
                    if org_id and sub:
                        return f"org:{org_id}:user:{sub}"
                    if sub:
                        return f"user:{sub}"
            except jwt.PyJWTError:
                digest = hashlib.sha256(raw_credential.encode("utf-8")).hexdigest()[:16]
                return f"ip:{client_ip}:cred:{digest}"

    return f"ip:{client_ip}"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce tiered rate limits before hitting database or external AI providers."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        settings: Settings | None = getattr(request.app.state, "settings", None)
        limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)

        if (
            settings is None
            or limiter is None
            or not settings.rate_limit_enabled
            or request.method == "OPTIONS"
            or request.url.path in _EXEMPT_PATHS
        ):
            return await call_next(request)

        tier, limit = classify_rate_limit_tier(request.url.path, settings)
        actor = _resolve_actor_key(request, tier=tier, settings=settings)
        bucket_key = f"rl:{tier}:{actor}"

        decision = await limiter.check(
            key=bucket_key,
            limit=limit,
            window_seconds=settings.rate_limit_window_seconds,
        )

        if not decision.allowed:
            request_id = structlog.contextvars.get_contextvars().get("request_id")
            logger.warning(
                "rate_limit_exceeded",
                tier=tier,
                limit=decision.limit,
                reset_after_seconds=decision.reset_after_seconds,
            )
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error_code": "rate_limit_exceeded",
                    "message": "Too many requests. Please retry after the rate-limit window resets.",
                    "request_id": str(request_id) if request_id else None,
                },
                headers={
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(decision.reset_after_seconds),
                    "Retry-After": str(decision.reset_after_seconds),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        response.headers["X-RateLimit-Reset"] = str(decision.reset_after_seconds)
        return response
