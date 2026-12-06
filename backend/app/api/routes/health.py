"""Service liveness and readiness endpoints."""

from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from app import __version__
from app.core.config import Settings
from app.core.readiness import ReadinessChecker, ReadinessReport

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


@router.get(
    "/ready",
    response_model=ReadinessReport,
    response_model_exclude_none=True,
    responses={
        status.HTTP_200_OK: {"model": ReadinessReport},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessReport},
    },
    summary="Service readiness check",
)
async def readiness_check(request: Request, response: Response) -> ReadinessReport:
    """Verify that PostgreSQL (with pgvector) and Redis are reachable."""
    checker: ReadinessChecker = request.app.state.readiness_checker
    report = await checker()
    if not report.is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report
