"""Tenant-scoped erasure for users/organizations and configurable data retention purges."""

from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.roles import OrganizationRole
from app.conversations.models import Conversation
from app.core.config import Settings
from app.core.exceptions import ConflictError, ForbiddenError, NotFoundError
from app.core.rate_limit import RateLimiter
from app.db.tenant import TenantContext, apply_rls_tenant_context
from app.ingestion.models import Document, DocumentChunk, IngestionJob, IngestionJobStatus
from app.privacy.schemas import (
    OrganizationDeleteRequest,
    OrganizationDeletionResponse,
    RetentionPolicyResponse,
    RetentionPurgeResponse,
    UserDeletionResponse,
)
from app.storage.base import StorageBackend
from app.tenants.audit import AuditService
from app.tenants.models import AuditLog, Membership, Organization, User
from app.workflows.models import WorkflowRun, WorkflowStatus

logger = structlog.get_logger("app.privacy")

_TERMINAL_WORKFLOW_STATUSES: tuple[str, ...] = (
    WorkflowStatus.COMPLETED.value,
    WorkflowStatus.REJECTED.value,
    WorkflowStatus.CANCELLED.value,
    WorkflowStatus.FAILED.value,
)
_TERMINAL_JOB_STATUSES: tuple[str, ...] = (
    IngestionJobStatus.SUCCEEDED.value,
    IngestionJobStatus.FAILED.value,
)

_IMPLEMENTED_GDPR_RIGHTS: tuple[str, ...] = (
    "Right to erasure for documents (raw binary, chunks, embeddings, jobs)",
    "Right to erasure for authenticated users (account, memberships, private conversations)",
    "Right to erasure for organizations by owner (all tenant records, binaries, and caches)",
    "Configurable data retention windows with dry-run and purge execution",
    "Content-free audit logging with automatic redaction of credentials and document content",
)

_NOT_YET_IMPLEMENTED_GDPR_RIGHTS: tuple[str, ...] = (
    "Automated scheduled background retention purge daemon (currently admin-triggered)",
    "Self-service machine-readable data portability export archive (ZIP/JSON bundle)",
    "Cryptographic backup erasure across point-in-time PostgreSQL snapshots",
)


class PrivacyAndRetentionService:
    """Executes GDPR-style erasure and tenant-scoped data retention enforcement."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        tenant: TenantContext,
        settings: Settings,
        storage: StorageBackend,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._session = session
        self._tenant = tenant
        self._settings = settings
        self._storage = storage
        self._rate_limiter = rate_limiter
        self._audit = AuditService(session=session, tenant=tenant)

    def get_retention_policy(self) -> RetentionPolicyResponse:
        """Return configured retention windows and implemented privacy guarantees."""
        return RetentionPolicyResponse(
            organization_id=self._tenant.organization_id,
            audit_logs_days=self._settings.retention_audit_logs_days,
            conversations_days=self._settings.retention_conversations_days,
            workflow_runs_days=self._settings.retention_workflow_runs_days,
            ingestion_jobs_days=self._settings.retention_ingestion_jobs_days,
            implemented_rights=list(_IMPLEMENTED_GDPR_RIGHTS),
            not_yet_implemented_rights=list(_NOT_YET_IMPLEMENTED_GDPR_RIGHTS),
        )

    async def purge_expired_data(self, *, dry_run: bool = False) -> RetentionPurgeResponse:
        """Purge (or count in dry_run mode) tenant records past configured retention cutoffs."""
        if self._tenant.role not in {OrganizationRole.OWNER, OrganizationRole.ADMIN}:
            raise ForbiddenError("Only organization admins or owners may execute retention purges.")

        now = datetime.now(tz=UTC)
        org_id = self._tenant.organization_id

        conv_cutoff = now - timedelta(days=self._settings.retention_conversations_days)
        wf_cutoff = now - timedelta(days=self._settings.retention_workflow_runs_days)
        job_cutoff = now - timedelta(days=self._settings.retention_ingestion_jobs_days)
        audit_cutoff = now - timedelta(days=self._settings.retention_audit_logs_days)

        conv_filter = (
            Conversation.organization_id == org_id,
            Conversation.updated_at < conv_cutoff,
        )
        wf_filter = (
            WorkflowRun.organization_id == org_id,
            WorkflowRun.status.in_(_TERMINAL_WORKFLOW_STATUSES),
            WorkflowRun.updated_at < wf_cutoff,
        )
        job_filter = (
            IngestionJob.organization_id == org_id,
            IngestionJob.status.in_(_TERMINAL_JOB_STATUSES),
            IngestionJob.updated_at < job_cutoff,
        )
        audit_filter = (
            AuditLog.organization_id == org_id,
            AuditLog.created_at < audit_cutoff,
        )

        conv_count = int(
            await self._session.scalar(select(func.count(Conversation.id)).where(*conv_filter)) or 0
        )
        wf_count = int(await self._session.scalar(select(func.count(WorkflowRun.id)).where(*wf_filter)) or 0)
        job_count = int(
            await self._session.scalar(select(func.count(IngestionJob.id)).where(*job_filter)) or 0
        )
        audit_count = int(
            await self._session.scalar(select(func.count(AuditLog.id)).where(*audit_filter)) or 0
        )

        if not dry_run:
            if conv_count > 0:
                await self._session.execute(delete(Conversation).where(*conv_filter))
            if wf_count > 0:
                await self._session.execute(delete(WorkflowRun).where(*wf_filter))
            if job_count > 0:
                await self._session.execute(delete(IngestionJob).where(*job_filter))
            if audit_count > 0:
                await self._session.execute(delete(AuditLog).where(*audit_filter))

            self._audit.record(
                action="retention.purge_executed",
                resource_type="organization",
                resource_id=org_id,
                details={
                    "conversations_purged": conv_count,
                    "workflow_runs_purged": wf_count,
                    "ingestion_jobs_purged": job_count,
                    "audit_logs_purged": audit_count,
                },
            )
            await self._session.commit()

        return RetentionPurgeResponse(
            organization_id=org_id,
            dry_run=dry_run,
            executed_at=now,
            conversations_purged=conv_count,
            workflow_runs_purged=wf_count,
            ingestion_jobs_purged=job_count,
            audit_logs_purged=audit_count,
        )

    async def delete_current_user(self) -> UserDeletionResponse:
        """Erase the authenticated user, their memberships, and private conversations."""
        user_id = self._tenant.user_id
        active_org_id = self._tenant.organization_id

        user = await self._session.get(User, user_id)
        if user is None:
            raise NotFoundError("User account not found.")

        memberships = list(
            (await self._session.scalars(select(Membership).where(Membership.user_id == user_id))).all()
        )

        # Enforce last-owner protection across all organizations the user belongs to.
        for mem in memberships:
            if mem.is_active and mem.role == OrganizationRole.OWNER.value:
                active_owner_count = int(
                    await self._session.scalar(
                        select(func.count(Membership.id)).where(
                            Membership.organization_id == mem.organization_id,
                            Membership.role == OrganizationRole.OWNER.value,
                            Membership.is_active.is_(True),
                        )
                    )
                    or 0
                )
                if active_owner_count <= 1:
                    raise ConflictError(
                        "Cannot delete account while you are the sole active owner of an "
                        "organization. Transfer ownership or delete the organization first."
                    )

        # Delete user-owned private conversations under each organization's RLS context.
        conversations_deleted = 0
        org_ids = {mem.organization_id for mem in memberships} | {active_org_id}
        for target_org_id in org_ids:
            await apply_rls_tenant_context(self._session, target_org_id)
            count_val = int(
                await self._session.scalar(
                    select(func.count(Conversation.id)).where(
                        Conversation.organization_id == target_org_id,
                        Conversation.user_id == user_id,
                    )
                )
                or 0
            )
            if count_val > 0:
                await self._session.execute(
                    delete(Conversation).where(
                        Conversation.organization_id == target_org_id,
                        Conversation.user_id == user_id,
                    )
                )
                conversations_deleted += count_val

        # Restore active org RLS context, record content-free audit row, then delete user.
        await apply_rls_tenant_context(self._session, active_org_id)
        self._audit.record(
            action="user.deleted",
            resource_type="user",
            resource_id=user_id,
            details={
                "deleted_user_id": str(user_id),
                "memberships_removed": len(memberships),
                "conversations_deleted": conversations_deleted,
            },
        )
        await self._session.flush()
        await self._session.delete(user)
        await self._session.commit()

        cache_cleared = 0
        if self._rate_limiter is not None:
            cache_cleared = await self._rate_limiter.clear_prefix(f"user:{user_id}")

        logger.info(
            "user_erased",
            deleted_user_id=str(user_id),
            organization_id=str(active_org_id),
            memberships_removed=len(memberships),
            conversations_deleted=conversations_deleted,
            cache_keys_cleared=cache_cleared,
        )
        return UserDeletionResponse(
            user_id=user_id,
            deleted=True,
            memberships_removed=len(memberships),
            conversations_deleted=conversations_deleted,
            cache_keys_cleared=cache_cleared,
        )

    async def delete_current_organization(
        self,
        payload: OrganizationDeleteRequest,
    ) -> OrganizationDeletionResponse:
        """Permanently erase the active organization, all derived DB records, binaries, and caches."""
        if self._tenant.role != OrganizationRole.OWNER:
            raise ForbiddenError("Only an organization owner may delete the organization.")

        org_id = self._tenant.organization_id
        actor_user_id = self._tenant.user_id
        org = await self._session.get(Organization, org_id)
        if org is None:
            raise NotFoundError("Organization not found.")

        if payload.confirm_slug != org.slug.lower():
            raise ConflictError("Confirmation slug does not match the active organization slug.")

        storage_keys = list(
            (
                await self._session.scalars(
                    select(Document.storage_key).where(Document.organization_id == org_id)
                )
            ).all()
        )
        chunks_count = int(
            await self._session.scalar(
                select(func.count(DocumentChunk.id)).where(DocumentChunk.organization_id == org_id)
            )
            or 0
        )
        conversations_count = int(
            await self._session.scalar(
                select(func.count(Conversation.id)).where(Conversation.organization_id == org_id)
            )
            or 0
        )
        workflows_count = int(
            await self._session.scalar(
                select(func.count(WorkflowRun.id)).where(WorkflowRun.organization_id == org_id)
            )
            or 0
        )

        # Deleting the Organization row cascades all tenant tables in PostgreSQL.
        await self._session.delete(org)
        await self._session.commit()

        files_deleted = 0
        for key in storage_keys:
            if self._storage.delete(str(key)):
                files_deleted += 1

        cache_cleared = 0
        if self._rate_limiter is not None:
            cache_cleared = await self._rate_limiter.clear_prefix(f"org:{org_id}")

        logger.info(
            "organization_erased",
            organization_id=str(org_id),
            actor_user_id=str(actor_user_id),
            documents_deleted=len(storage_keys),
            storage_files_deleted=files_deleted,
            chunks_deleted=chunks_count,
            conversations_deleted=conversations_count,
            workflows_deleted=workflows_count,
            cache_keys_cleared=cache_cleared,
        )
        return OrganizationDeletionResponse(
            organization_id=org_id,
            deleted=True,
            documents_deleted=len(storage_keys),
            storage_files_deleted=files_deleted,
            chunks_deleted=chunks_count,
            conversations_deleted=conversations_count,
            workflows_deleted=workflows_count,
            cache_keys_cleared=cache_cleared,
        )
