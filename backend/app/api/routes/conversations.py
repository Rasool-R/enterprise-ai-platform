"""Multi-turn conversation management and conversation-backed RAG endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.conversations.schemas import (
    ConversationCreateRequest,
    ConversationDeletionResponse,
    ConversationDetailResponse,
    ConversationMessageRequest,
    ConversationResponse,
)
from app.conversations.service import ConversationService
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

router = APIRouter(prefix="/conversations", tags=["conversations"])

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


def _to_rag_request(
    conversation_id: uuid.UUID,
    payload: ConversationMessageRequest,
) -> RagQueryRequest:
    return RagQueryRequest(
        query=payload.query,
        top_k=payload.top_k,
        min_score=payload.min_score,
        document_ids=payload.document_ids,
        retrieval_mode=payload.retrieval_mode,
        use_reranker=payload.use_reranker,
        conversation_id=conversation_id,
        rewrite_followup=payload.rewrite_followup,
    )


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new multi-turn RAG conversation",
)
async def create_conversation(
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    payload: ConversationCreateRequest | None = None,
) -> ConversationResponse:
    """Create a private multi-turn conversation scoped to the caller and organization."""
    service = ConversationService(session=session, tenant=tenant)
    return await service.create_conversation(payload or ConversationCreateRequest())


@router.get(
    "",
    response_model=list[ConversationResponse],
    summary="List caller's conversations in the active organization",
)
async def list_conversations(
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ConversationResponse]:
    """Return conversations owned by the authenticated user inside the active tenant."""
    service = ConversationService(session=session, tenant=tenant)
    return await service.list_conversations(limit=limit, offset=offset)


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get one conversation with ordered message history",
)
async def get_conversation(
    conversation_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationDetailResponse:
    """Fetch conversation summary, usage totals, and ordered message turns."""
    service = ConversationService(session=session, tenant=tenant)
    return await service.get_conversation(conversation_id)


@router.post(
    "/{conversation_id}/messages",
    response_model=RagQueryResponse,
    summary="Send a follow-up question inside a conversation",
)
async def send_conversation_message(
    request: Request,
    conversation_id: uuid.UUID,
    payload: ConversationMessageRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> RagQueryResponse:
    """Run grounded RAG with conversation memory windowing and follow-up query rewriting."""
    rag_service = _build_rag_service(request, tenant, session)
    return await rag_service.query(_to_rag_request(conversation_id, payload))


@router.post(
    "/{conversation_id}/messages/stream",
    summary="Stream a grounded conversation reply via Server-Sent Events",
)
async def stream_conversation_message(
    request: Request,
    conversation_id: uuid.UUID,
    payload: ConversationMessageRequest,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> StreamingResponse:
    """Execute conversation-backed grounded RAG and stream verified SSE frames."""
    rag_service = _build_rag_service(request, tenant, session)
    response = await rag_service.query(_to_rag_request(conversation_id, payload))
    return StreamingResponse(
        stream_verified_rag_response(response),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.delete(
    "/{conversation_id}",
    response_model=ConversationDeletionResponse,
    summary="Delete a conversation and all persisted messages",
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    tenant: Annotated[TenantContext, Depends(require_permission(Permission.RAG_QUERY))],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationDeletionResponse:
    """Permanently delete a user-owned conversation and record a content-free audit event."""
    service = ConversationService(session=session, tenant=tenant)
    return await service.delete_conversation(conversation_id)
