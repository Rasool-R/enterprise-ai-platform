"""Grounded RAG query and SSE streaming HTTP endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.core.metrics import MetricsCollector
from app.core.tracing import LLMTracer
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.rag.reranker import ChunkReranker
from app.rag.schemas import RagQueryRequest, RagQueryResponse
from app.rag.service import RagService
from app.rag.streaming import stream_verified_rag_response

router = APIRouter(prefix="/rag", tags=["rag"])

_SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def _build_rag_service(
    request: Request,
    tenant: TenantContext,
    session: AsyncSession,
) -> RagService:
    settings: Settings = request.app.state.settings
    embedding_provider: EmbeddingProvider = request.app.state.embedding_provider
    llm_provider: LLMProvider = request.app.state.llm_provider
    reranker: ChunkReranker | None = request.app.state.reranker
    metrics: MetricsCollector = request.app.state.metrics
    tracer: LLMTracer | None = getattr(request.app.state, "tracer", None)
    return RagService(
        session=session,
        tenant=tenant,
        settings=settings,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        reranker=reranker,
        metrics=metrics,
        tracer=tracer,
    )


@router.post(
    "/query",
    response_model=RagQueryResponse,
    summary="Query organization knowledge base with grounded citations",
)
async def query_knowledge_base(
    request: Request,
    payload: RagQueryRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> RagQueryResponse:
    """Retrieve tenant-scoped chunks via dense, keyword, or hybrid RRF and cite sources."""
    service = _build_rag_service(request, tenant, session)
    return await service.query(payload)


@router.post(
    "/query/stream",
    summary="Stream a citation-verified RAG answer via Server-Sent Events",
)
async def stream_knowledge_base_query(
    request: Request,
    payload: RagQueryRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> StreamingResponse:
    """Execute grounded RAG with citation verification and stream verified SSE frames."""
    service = _build_rag_service(request, tenant, session)
    response = await service.query(payload)
    return StreamingResponse(
        stream_verified_rag_response(response),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
