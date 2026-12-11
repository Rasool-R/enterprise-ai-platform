"""Structured contract expiry analysis and cross-document proposal comparison routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.analysis.schemas import (
    ContractExpiryAnalysisRequest,
    ContractExpiryAnalysisResponse,
    ProposalComparisonRequest,
    ProposalComparisonResponse,
)
from app.analysis.service import DocumentAnalysisService
from app.api.dependencies import require_permission
from app.auth.roles import Permission
from app.core.config import Settings
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.llm.chat import LLMProvider
from app.llm.embeddings import EmbeddingProvider
from app.rag.reranker import ChunkReranker

router = APIRouter(prefix="/analysis", tags=["analysis"])


def _build_analysis_service(
    request: Request,
    tenant: TenantContext,
    session: AsyncSession,
) -> DocumentAnalysisService:
    settings: Settings = request.app.state.settings
    embedding_provider: EmbeddingProvider = request.app.state.embedding_provider
    llm_provider: LLMProvider = request.app.state.llm_provider
    reranker: ChunkReranker | None = request.app.state.reranker
    return DocumentAnalysisService(
        session=session,
        tenant=tenant,
        settings=settings,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        reranker=reranker,
    )


@router.post(
    "/contracts/expiring",
    response_model=ContractExpiryAnalysisResponse,
    summary="Analyze contracts expiring within a target window with validated dates",
)
async def analyze_expiring_contracts(
    request: Request,
    payload: ContractExpiryAnalysisRequest,
    tenant: Annotated[
        TenantContext,
        Depends(require_permission(Permission.DOCUMENTS_READ, Permission.RAG_QUERY)),
    ],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ContractExpiryAnalysisResponse:
    """Parse Gregorian and Shamsi expiry dates deterministically with validated LLM fallback."""
    service = _build_analysis_service(request, tenant, session)
    return await service.analyze_expiring_contracts(payload)


@router.post(
    "/proposals/compare",
    response_model=ProposalComparisonResponse,
    summary="Compare multiple uploaded proposals along explicit criteria with evidence",
)
async def compare_proposals(
    request: Request,
    payload: ProposalComparisonRequest,
    tenant: Annotated[
        TenantContext,
        Depends(require_permission(Permission.DOCUMENTS_READ, Permission.RAG_QUERY)),
    ],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ProposalComparisonResponse:
    """Evaluate selected proposals per criterion with verified citations and refusal gating."""
    service = _build_analysis_service(request, tenant, session)
    return await service.compare_proposals(payload)
