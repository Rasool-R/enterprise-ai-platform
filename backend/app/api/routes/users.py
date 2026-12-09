"""Authenticated user profile endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_tenant_context
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.tenants.schemas import CurrentUserResponse
from app.tenants.service import TenantService

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me", response_model=CurrentUserResponse, summary="Get current user profile")
async def get_me(
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> CurrentUserResponse:
    """Return the authenticated caller's profile and active tenant role."""
    service = TenantService(session=session, tenant=tenant)
    return await service.get_current_user()
