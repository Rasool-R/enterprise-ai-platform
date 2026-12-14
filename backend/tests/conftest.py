"""Shared pytest fixtures for backend tests."""

import asyncio
import hashlib
import math
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path

import pytest
from app.core.config import Settings
from app.core.readiness import DependencyCheck, ReadinessReport
from app.db.session import create_db_engine, get_db_session
from app.llm.chat import ChatMessage, LLMCompletionResult, LLMUsage
from app.llm.embeddings import EmbeddingBatchResult
from app.main import create_app
from app.storage.local import LocalStorageBackend
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class FakeIngestionDispatcher:
    """In-memory Celery dispatcher double recording enqueued ingestion jobs."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.enqueued: list[dict[str, str | None]] = []

    def enqueue_document_ingestion(
        self,
        *,
        job_id: uuid.UUID,
        organization_id: uuid.UUID,
        document_id: uuid.UUID,
        user_id: uuid.UUID | None,
    ) -> str:
        if self.fail_with is not None:
            raise self.fail_with
        self.enqueued.append(
            {
                "job_id": str(job_id),
                "organization_id": str(organization_id),
                "document_id": str(document_id),
                "user_id": str(user_id) if user_id is not None else None,
            }
        )
        return str(job_id)


class FakeEmbeddingProvider:
    """Deterministic unit-norm embedding provider for offline unit and DB tests."""

    def __init__(
        self,
        *,
        model_name: str = "test-multilingual-embed",
        model_version: str = "v1",
        dimension: int = 8,
    ) -> None:
        self._model_name = model_name
        self._model_version = model_version
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        vectors: list[tuple[float, ...]] = []
        total_tokens = 0
        for text in texts:
            digest = hashlib.sha256(f"{self._model_name}:{text}".encode()).digest()
            raw = [((digest[i % len(digest)] / 255.0) * 2.0) - 1.0 for i in range(self._dimension)]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append(tuple(round(v / norm, 6) for v in raw))
            total_tokens += max(1, len(text) // 4)
        return EmbeddingBatchResult(
            vectors=tuple(vectors),
            model_name=self._model_name,
            model_version=self._model_version,
            dimension=self._dimension,
            prompt_tokens=total_tokens,
            estimated_cost_usd=round((total_tokens / 1_000_000.0) * 0.02, 8),
        )


class FakeLLMProvider:
    """Deterministic offline LLM provider recording call history for tests."""

    def __init__(
        self,
        *,
        model_name: str = "test-llm-model",
        response_text: str = "Grounded answer based on source [1].",
        responder: Callable[[Sequence[ChatMessage]], str] | None = None,
    ) -> None:
        self._model_name = model_name
        self.response_text = response_text
        self.responder = responder
        self.calls: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMCompletionResult:
        _ = (temperature, max_tokens)
        recorded = list(messages)
        self.calls.append(recorded)
        content = self.responder(recorded) if self.responder is not None else self.response_text
        prompt_tokens = sum(max(1, len(m.content) // 4) for m in recorded)
        completion_tokens = max(1, len(content) // 4)
        total_tokens = prompt_tokens + completion_tokens
        cost = round(
            (prompt_tokens / 1_000_000.0) * 0.15 + (completion_tokens / 1_000_000.0) * 0.60,
            8,
        )
        return LLMCompletionResult(
            content=content,
            model=self._model_name,
            finish_reason="stop",
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=cost,
            ),
            latency_ms=1.5,
        )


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
        llm_model="test-llm-model",
        embedding_model="test-multilingual-embed",
        embedding_model_version="v1",
        embedding_dimension=8,
        celery_max_retries=2,
        celery_retry_backoff_seconds=5,
        rate_limit_backend="memory",
        rate_limit_auth_per_window=200,
        rate_limit_ai_per_window=200,
        rate_limit_default_per_window=500,
        database_url="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        redis_url="redis://localhost:6379/0",
    )


@pytest.fixture
def fake_readiness_checker() -> FakeReadinessChecker:
    """Return a mutable readiness checker defaulting to ready."""
    return FakeReadinessChecker(ready=True)


@pytest.fixture
def fake_embedding_provider() -> FakeEmbeddingProvider:
    """Return a deterministic embedding provider for isolated tests."""
    return FakeEmbeddingProvider()


@pytest.fixture
def fake_llm_provider() -> FakeLLMProvider:
    """Return a deterministic LLM provider for isolated tests."""
    return FakeLLMProvider()


@pytest.fixture
def fake_ingestion_dispatcher() -> FakeIngestionDispatcher:
    """Return a deterministic background job dispatcher double."""
    return FakeIngestionDispatcher()


@pytest.fixture
async def app(
    test_settings: Settings,
    fake_readiness_checker: FakeReadinessChecker,
    fake_embedding_provider: FakeEmbeddingProvider,
    fake_llm_provider: FakeLLMProvider,
    fake_ingestion_dispatcher: FakeIngestionDispatcher,
) -> AsyncIterator[FastAPI]:
    """Create an isolated FastAPI app instance and dispose resources after use."""
    application = create_app(
        settings=test_settings,
        readiness_checker=fake_readiness_checker,
        storage_backend=LocalStorageBackend(test_settings.storage_local_root),
        embedding_provider=fake_embedding_provider,
        llm_provider=fake_llm_provider,
        ingestion_dispatcher=fake_ingestion_dispatcher,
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
    fake_embedding_provider: FakeEmbeddingProvider,
    fake_llm_provider: FakeLLMProvider,
    fake_ingestion_dispatcher: FakeIngestionDispatcher,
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
        llm_model="test-llm-model",
        embedding_model="test-multilingual-embed",
        embedding_model_version="v1",
        embedding_dimension=8,
        celery_max_retries=2,
        celery_retry_backoff_seconds=5,
        rate_limit_backend="memory",
        rate_limit_auth_per_window=200,
        rate_limit_ai_per_window=200,
        rate_limit_default_per_window=500,
    )
    application = create_app(
        settings=live_settings,
        readiness_checker=fake_readiness_checker,
        storage_backend=LocalStorageBackend(live_settings.storage_local_root),
        embedding_provider=fake_embedding_provider,
        llm_provider=fake_llm_provider,
        ingestion_dispatcher=fake_ingestion_dispatcher,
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
