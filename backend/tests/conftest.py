"""Shared pytest fixtures for backend tests."""

import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from app.core.config import Settings
from app.core.readiness import DependencyCheck, ReadinessReport
from app.db.session import create_db_engine, get_db_session
from app.main import create_app
from app.storage.local import LocalStorageBackend
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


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
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings configured for unit/API tests."""
    return Settings(
        environment="test",
        debug=False,
        log_level="WARNING",
        log_format="json",
        jwt_secret_key="test-jwt-secret-key-at-least-32-characters-long",
        storage_local_root=str(tmp_path / "storage"),
        max_upload_size_bytes=1024 * 1024,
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
        storage_backend=LocalStorageBackend(test_settings.storage_local_root),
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


@pytest.fixture
async def db_session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide a PostgreSQL session factory wrapped in a rolled-back transaction."""
    live_settings = Settings()
    engine = create_db_engine(live_settings)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            session_factory = async_sessionmaker(
                bind=connection,
                class_=AsyncSession,
                expire_on_commit=False,
                autoflush=False,
                join_transaction_mode="create_savepoint",
            )
            try:
                yield session_factory
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


@pytest.fixture
async def db_app(
    tmp_path: Path,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_readiness_checker: FakeReadinessChecker,
) -> AsyncIterator[FastAPI]:
    """Create a FastAPI app wired to an isolated rolled-back PostgreSQL transaction."""
    live_settings = Settings(
        environment="test",
        debug=False,
        log_level="WARNING",
        log_format="json",
        jwt_secret_key="test-jwt-secret-key-at-least-32-characters-long",
        storage_local_root=str(tmp_path / "storage"),
        max_upload_size_bytes=1024 * 1024,
    )
    application = create_app(
        settings=live_settings,
        readiness_checker=fake_readiness_checker,
        storage_backend=LocalStorageBackend(live_settings.storage_local_root),
    )

    async def _override_db_session() -> AsyncIterator[AsyncSession]:
        async with db_session_factory() as session:
            yield session

    application.dependency_overrides[get_db_session] = _override_db_session
    try:
        yield application
    finally:
        application.dependency_overrides.clear()
        await application.state.db_engine.dispose()


@pytest.fixture
async def db_client(db_app: FastAPI) -> AsyncIterator[AsyncClient]:
    """Return an async HTTPX client backed by a real PostgreSQL transaction."""
    transport = ASGITransport(app=db_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
