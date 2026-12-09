"""Authentication HTTP endpoints (register, login, refresh)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.schemas import AuthResponse, LoginRequest, RefreshRequest, RegisterRequest
from app.auth.service import AuthService
from app.core.config import Settings
from app.db.session import get_db_session

router = APIRouter(prefix="/auth", tags=["auth"])


def _get_auth_service(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> AuthService:
    settings: Settings = request.app.state.settings
    return AuthService(session=session, settings=settings)


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user and organization",
)
async def register(
    payload: RegisterRequest,
    service: Annotated[AuthService, Depends(_get_auth_service)],
) -> AuthResponse:
    """Create a new tenant organization with the caller as its owner."""
    return await service.register(payload)


@router.post(
    "/login",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and issue access/refresh tokens",
)
async def login(
    payload: LoginRequest,
    service: Annotated[AuthService, Depends(_get_auth_service)],
) -> AuthResponse:
    """Verify credentials and return tenant-scoped JWT tokens."""
    return await service.login(payload)


@router.post(
    "/refresh",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh access and refresh tokens",
)
async def refresh(
    payload: RefreshRequest,
    service: Annotated[AuthService, Depends(_get_auth_service)],
) -> AuthResponse:
    """Exchange a valid refresh token for a new token pair."""
    return await service.refresh(payload)
