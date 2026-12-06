"""Shared pytest fixtures for backend tests."""

from collections.abc import AsyncIterator

import pytest
from app.core.config import Settings
from app.core.readiness import DependencyCheck, ReadinessReport
from app.main import create_app
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient


class FakeReadinessChecker:
    """Deterministic readiness checker for isolated API tests."""

    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready

    async def __call__(self) -> ReadinessReport:
        if self.ready:
            return ReadinessReport(
                status="ready",
                checks={
                    "postgres": DependencyCheck(
                        status="ok",
                        latency_ms=1.0,
                        detail="pgvector enabled",
                    ),
                    "redis": DependencyCheck(status="ok", latency_ms=0.5),
                },
            )
        return ReadinessReport(
            status="not_ready",
            checks={
                "postgres": DependencyCheck(
                    status="ok",
                    latency_ms=1.0,
                    detail="pgvector enabled",
                ),
                "redis": DependencyCheck(
                    status="error",
                    latency_ms=2.0,
                    detail="Redis connection failed.",
                ),
            },
        )


@pytest.fixture
def test_settings() -> Settings:
    """Return isolated Settings configured for tests."""
    return Settings(
        environment="test",
        debug=False,
        log_level="WARNING",
        log_format="json",
        database_url="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        redis_url="redis://localhost:6379/0",
    )


@pytest.fixture
def fake_readiness_checker() -> FakeReadinessChecker:
    """Return a mutable readiness checker defaulting to ready."""
    return FakeReadinessChecker(ready=True)


@pytest.fixture
async def app(
    test_settings: Settings,
    fake_readiness_checker: FakeReadinessChecker,
) -> AsyncIterator[FastAPI]:
    """Create an isolated FastAPI app instance and dispose resources after use."""
    application = create_app(
        settings=test_settings,
        readiness_checker=fake_readiness_checker,
    )
    try:
        yield application
    finally:
        await application.state.db_engine.dispose()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    """Return an async HTTPX client bound to the ASGI application."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
