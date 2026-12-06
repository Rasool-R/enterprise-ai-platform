"""Service health endpoints."""

from typing import Literal

from app import __version__
from app.core.config import Settings
from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(tags=["system"])


class HealthResponse(BaseModel):
    """Liveness response payload."""

    status: Literal["ok"]
    service: str
    version: str
    environment: str


@router.get("/health", response_model=HealthResponse, summary="Service liveness check")
async def health_check(request: Request) -> HealthResponse:
    """Confirm the API process is running and responsive."""
    settings: Settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=__version__,
        environment=settings.environment,
    )
