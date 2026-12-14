"""Privacy erasure (user/organization deletion) and data retention policy endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_tenant_context
from app.core.config import Settings
from app.core.rate_limit import RateLimiter
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.privacy.schemas import (
    OrganizationDeleteRequest,
    OrganizationDeletionResponse,
    RetentionPolicyResponse,
    RetentionPurgeRequest,
    RetentionPurgeResponse,
    UserDeletionResponse,
)
from app.privacy.service import PrivacyAndRetentionService
from app.storage.base import StorageBackend

router = APIRouter(tags=["privacy"])


def _build_privacy_service(
    request: Request,
    tenant: TenantContext,
    session: AsyncSession,
) -> PrivacyAndRetentionService:
    settings: Settings = request.app.state.settings
    storage: StorageBackend = request.app.state.storage_backend
    rate_limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    return PrivacyAndRetentionService(
        session=session,
        tenant=tenant,
        settings=settings,
        storage=storage,
        rate_limiter=rate_limiter,
    )


@router.delete(
    "/users/me",
    response_model=UserDeletionResponse,
    summary="Permanently delete the authenticated user account and private conversations",
)
async def delete_current_user(
    request: Request,
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> UserDeletionResponse:
    """Erase the caller's user account unless they are the sole active owner of an organization."""
    service = _build_privacy_service(request, tenant, session)
    return await service.delete_current_user()


@router.delete(
    "/organizations/current",
    response_model=OrganizationDeletionResponse,
    summary="Permanently delete the active organization and all derived data",
)
async def delete_current_organization(
    request: Request,
    payload: OrganizationDeleteRequest,
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> OrganizationDeletionResponse:
    """Erase the organization, documents, binaries, vectors, conversations, and workflows."""
    service = _build_privacy_service(request, tenant, session)
    return await service.delete_current_organization(payload)


@router.get(
    "/organizations/current/retention",
    response_model=RetentionPolicyResponse,
    summary="View active organization data retention policy and privacy controls",
)
async def get_retention_policy(
    request: Request,
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> RetentionPolicyResponse:
    """Return configured retention windows and implemented GDPR-style controls."""
    service = _build_privacy_service(request, tenant, session)
    return service.get_retention_policy()


@router.post(
    "/organizations/current/retention/purge",
    response_model=RetentionPurgeResponse,
    summary="Purge or dry-run expired organization records under the retention policy",
)
async def purge_expired_data(
    request: Request,
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    payload: RetentionPurgeRequest | None = None,
) -> RetentionPurgeResponse:
    """Admin/owner endpoint removing expired conversations, terminal workflows, jobs, and logs."""
    service = _build_privacy_service(request, tenant, session)
    resolved_payload = payload or RetentionPurgeRequest()
    return await service.purge_expired_data(dry_run=resolved_payload.dry_run)
