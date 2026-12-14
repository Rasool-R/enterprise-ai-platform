"""FastAPI application entrypoint and factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.middleware import RequestContextMiddleware
from app.api.routes.analysis import router as analysis_router
from app.api.routes.approvals import router as approvals_router
from app.api.routes.auth import router as auth_router
from app.api.routes.conversations import router as conversations_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.jobs import router as jobs_router
from app.api.routes.metrics import router as metrics_router
from app.api.routes.organizations import router as organizations_router
from app.api.routes.privacy import router as privacy_router
from app.api.routes.rag import router as rag_router
from app.api.routes.tools import router as tools_router
from app.api.routes.users import router as users_router
from app.api.routes.workflows import router as workflows_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.metrics import MetricsCollector
from app.core.rate_limit import RateLimiter, RateLimitMiddleware, build_rate_limiter
from app.core.readiness import DefaultReadinessChecker, ReadinessChecker
from app.core.tracing import LLMTracer, build_tracer
from app.db.session import create_db_engine, create_session_factory
from app.llm.chat import LLMProvider, build_llm_provider
from app.llm.embeddings import EmbeddingProvider, build_embedding_provider
from app.rag.reranker import ChunkReranker, build_reranker
from app.storage.base import StorageBackend
from app.storage.local import LocalStorageBackend
from app.tools.builtins import default_tool_registry
from app.tools.registry import ToolRegistry
from app.workers.dispatcher import CeleryIngestionDispatcher, IngestionJobDispatcher

logger = structlog.get_logger("app.lifecycle")


def create_app(
    settings: Settings | None = None,
    readiness_checker: ReadinessChecker | None = None,
    storage_backend: StorageBackend | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    tool_registry: ToolRegistry | None = None,
    metrics: MetricsCollector | None = None,
    ingestion_dispatcher: IngestionJobDispatcher | None = None,
    reranker: ChunkReranker | None = None,
    rate_limiter: RateLimiter | None = None,
    tracer: LLMTracer | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        log_level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    resolved_metrics = metrics or MetricsCollector()
    db_engine = create_db_engine(resolved_settings)
    session_factory = create_session_factory(db_engine)
    resolved_storage = storage_backend or LocalStorageBackend(resolved_settings.storage_local_root)
    resolved_embeddings = embedding_provider or build_embedding_provider(resolved_settings)
    resolved_llm = llm_provider or build_llm_provider(resolved_settings)
    resolved_tools = tool_registry or default_tool_registry(
        metrics=resolved_metrics,
        global_allowlist=resolved_settings.tool_allowlist_set,
    )
    resolved_dispatcher = ingestion_dispatcher or CeleryIngestionDispatcher()
    resolved_reranker = reranker if reranker is not None else build_reranker(resolved_settings)
    resolved_rate_limiter = rate_limiter or build_rate_limiter(resolved_settings)
    resolved_tracer = tracer or build_tracer(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "service_starting",
            service=resolved_settings.app_name,
            version=__version__,
            environment=resolved_settings.environment,
            tracer=resolved_tracer.provider_name,
        )
        try:
            yield
        finally:
            await resolved_tracer.close()
            await resolved_rate_limiter.close()
            await db_engine.dispose()
            logger.info("service_stopping", service=resolved_settings.app_name)

    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.metrics = resolved_metrics
    application.state.db_engine = db_engine
    application.state.session_factory = session_factory
    application.state.storage_backend = resolved_storage
    application.state.embedding_provider = resolved_embeddings
    application.state.llm_provider = resolved_llm
    application.state.tool_registry = resolved_tools
    application.state.ingestion_dispatcher = resolved_dispatcher
    application.state.reranker = resolved_reranker
    application.state.rate_limiter = resolved_rate_limiter
    application.state.tracer = resolved_tracer
    application.state.readiness_checker = readiness_checker or DefaultReadinessChecker(
        database_url=resolved_settings.database_url,
        redis_url=resolved_settings.redis_url,
        timeout_seconds=resolved_settings.readiness_check_timeout_seconds,
    )

    # Registration order is innermost-first: RequestContext -> CORS -> RateLimit -> Router.
    application.add_middleware(RateLimitMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(RequestContextMiddleware)

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(metrics_router)
    application.include_router(auth_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(users_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(organizations_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(privacy_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(documents_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(jobs_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(rag_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(conversations_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(analysis_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(tools_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(workflows_router, prefix=resolved_settings.api_v1_prefix)
    application.include_router(approvals_router, prefix=resolved_settings.api_v1_prefix)

    return application


app = create_app()
