"""Built-in enterprise read-only and approval-gated side-effect tools."""

import uuid
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.analysis.contracts import extract_contract_deterministic
from app.auth.roles import Permission
from app.core.metrics import MetricsCollector
from app.ingestion.models import DocumentStatus
from app.ingestion.repository import DocumentChunkRepository, DocumentRepository
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from app.tenants.audit import AuditService
from app.tools.base import BaseTool, ToolExecutionContext, ToolRiskLevel
from app.tools.registry import ToolRegistry


class SearchKnowledgeBaseInput(BaseModel):
    """Input schema for grounded knowledge-base search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)


class SearchKnowledgeBaseTool(BaseTool[SearchKnowledgeBaseInput]):
    """Read-only tool querying the tenant's indexed pgvector knowledge base."""

    name = "search_knowledge_base"
    description = "Search the organization's indexed documents and return a citation-grounded answer."
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.RAG_QUERY
    requires_approval = False

    @property
    def input_model(self) -> type[SearchKnowledgeBaseInput]:
        return SearchKnowledgeBaseInput

    async def run(
        self,
        params: SearchKnowledgeBaseInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        service = RagService(
            session=ctx.session,
            tenant=ctx.tenant,
            settings=ctx.settings,
            embedding_provider=ctx.embedding_provider,
            llm_provider=ctx.llm_provider,
        )
        response = await service.query(
            RagQueryRequest(
                query=params.query,
                top_k=params.top_k,
                min_score=params.min_score,
                document_ids=params.document_ids,
            )
        )
        return response.model_dump(mode="json")


class ListDocumentsInput(BaseModel):
    """Input schema for listing tenant documents."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=100)
    status: DocumentStatus | None = None


class ListDocumentsTool(BaseTool[ListDocumentsInput]):
    """Read-only tool listing uploaded documents belonging to the active organization."""

    name = "list_documents"
    description = "List metadata and ingestion statuses of documents in the active organization."
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.DOCUMENTS_READ
    requires_approval = False

    @property
    def input_model(self) -> type[ListDocumentsInput]:
        return ListDocumentsInput

    async def run(
        self,
        params: ListDocumentsInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        repo = DocumentRepository(session=ctx.session, tenant=ctx.tenant)
        docs = await repo.list_documents(limit=params.limit, status_filter=params.status)
        return {
            "count": len(docs),
            "documents": [
                {
                    "id": str(doc.id),
                    "filename": doc.filename,
                    "document_type": doc.document_type,
                    "status": doc.status,
                    "size_bytes": doc.size_bytes,
                }
                for doc in docs
            ],
        }


class AnalyzeExpiringContractsInput(BaseModel):
    """Input schema for deterministic scanning of expiring contracts in the tenant."""

    model_config = ConfigDict(extra="forbid")

    window_days: int = Field(default=90, ge=1, le=730)
    reference_date: date | None = None
    include_non_expiring: bool = False


class AnalyzeExpiringContractsTool(BaseTool[AnalyzeExpiringContractsInput]):
    """Read-only deterministic scanner identifying expiring Gregorian/Shamsi contracts and owners."""

    name = "analyze_expiring_contracts"
    description = (
        "Deterministically scan ready organization documents for contracts expiring within "
        "a target day window, returning Gregorian/Shamsi dates, owner emails, and citations."
    )
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.RAG_QUERY
    requires_approval = False

    @property
    def input_model(self) -> type[AnalyzeExpiringContractsInput]:
        return AnalyzeExpiringContractsInput

    async def run(
        self,
        params: AnalyzeExpiringContractsInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        ref_date = params.reference_date or datetime.now(tz=UTC).date()
        doc_repo = DocumentRepository(session=ctx.session, tenant=ctx.tenant)
        chunk_repo = DocumentChunkRepository(session=ctx.session, tenant=ctx.tenant)
        docs = await doc_repo.list_documents(limit=50, status_filter=DocumentStatus.READY)

        records = []
        for doc in docs:
            chunks = await chunk_repo.list_for_document(doc.id, limit=500)
            rec = extract_contract_deterministic(
                doc,
                chunks,
                reference_date=ref_date,
                window_days=params.window_days,
            )
            if params.include_non_expiring or rec.status in {"expiring_within_window", "expired"}:
                records.append(rec.model_dump(mode="json"))

        return {
            "reference_date": ref_date.isoformat(),
            "window_days": params.window_days,
            "total_documents_scanned": len(docs),
            "matching_contracts_count": len(records),
            "contracts": records,
        }


class DraftEmailNotificationInput(BaseModel):
    """Input schema for drafting a non-sent stakeholder email notification for review."""

    model_config = ConfigDict(extra="forbid")

    recipient_email: EmailStr
    subject: str = Field(min_length=3, max_length=200)
    message: str = Field(min_length=5, max_length=2000)
    related_document_ids: list[uuid.UUID] = Field(default_factory=list, max_length=20)


class DraftEmailNotificationTool(BaseTool[DraftEmailNotificationInput]):
    """Read-only tool preparing a structured notification email draft without sending."""

    name = "draft_email_notification"
    description = "Prepare a structured email notification draft for review without sending it externally."
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.WORKFLOWS_RUN
    requires_approval = False

    @property
    def input_model(self) -> type[DraftEmailNotificationInput]:
        return DraftEmailNotificationInput

    async def run(
        self,
        params: DraftEmailNotificationInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        return {
            "draft_id": f"DRF-{uuid.uuid4().hex[:10].upper()}",
            "status": "drafted",
            "requires_approval_to_send": True,
            "recipient_email": str(params.recipient_email),
            "subject": params.subject,
            "message": params.message,
            "related_document_ids": [str(doc_id) for doc_id in params.related_document_ids],
            "organization_id": str(ctx.tenant.organization_id),
        }


class CreateComplianceTicketInput(BaseModel):
    """Input schema for creating an audited compliance or action ticket."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=200)
    summary: str = Field(min_length=5, max_length=2000)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    related_document_ids: list[uuid.UUID] = Field(default_factory=list, max_length=20)


class CreateComplianceTicketTool(BaseTool[CreateComplianceTicketInput]):
    """Approval-gated side-effect tool creating an enterprise compliance ticket."""

    name = "create_compliance_ticket"
    description = "Create a tracked compliance or renewal follow-up ticket. Requires human approval."
    risk_level = ToolRiskLevel.HIGH_IMPACT
    required_permission = Permission.TOOLS_EXECUTE
    requires_approval = True

    @property
    def input_model(self) -> type[CreateComplianceTicketInput]:
        return CreateComplianceTicketInput

    async def run(
        self,
        params: CreateComplianceTicketInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        ticket_id = f"TKT-{uuid.uuid4().hex[:10].upper()}"
        audit = AuditService(session=ctx.session, tenant=ctx.tenant)
        audit.record(
            action="tool.compliance_ticket_created",
            resource_type="compliance_ticket",
            resource_id=ticket_id,
            details={
                "priority": params.priority,
                "related_document_count": len(params.related_document_ids),
            },
        )
        await ctx.session.flush()
        return {
            "ticket_id": ticket_id,
            "status": "created",
            "title": params.title,
            "priority": params.priority,
            "related_document_ids": [str(doc_id) for doc_id in params.related_document_ids],
            "organization_id": str(ctx.tenant.organization_id),
        }


class SendExternalNotificationInput(BaseModel):
    """Input schema for dispatching an external stakeholder notification."""

    model_config = ConfigDict(extra="forbid")

    recipient_email: EmailStr
    subject: str = Field(min_length=3, max_length=200)
    message: str = Field(min_length=5, max_length=2000)


class SendExternalNotificationTool(BaseTool[SendExternalNotificationInput]):
    """Approval-gated side-effect tool queuing an external notification."""

    name = "send_external_notification"
    description = "Queue an external email notification to a stakeholder. Requires human approval."
    risk_level = ToolRiskLevel.HIGH_IMPACT
    required_permission = Permission.TOOLS_EXECUTE
    requires_approval = True

    @property
    def input_model(self) -> type[SendExternalNotificationInput]:
        return SendExternalNotificationInput

    async def run(
        self,
        params: SendExternalNotificationInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        notification_id = f"NTF-{uuid.uuid4().hex[:10].upper()}"
        audit = AuditService(session=ctx.session, tenant=ctx.tenant)
        audit.record(
            action="tool.external_notification_queued",
            resource_type="external_notification",
            resource_id=notification_id,
            details={
                "recipient_domain": str(params.recipient_email).split("@")[-1],
            },
        )
        await ctx.session.flush()
        return {
            "notification_id": notification_id,
            "status": "queued",
            "recipient_email": str(params.recipient_email),
            "subject": params.subject,
            "organization_id": str(ctx.tenant.organization_id),
        }


class ScheduleCalendarReminderInput(BaseModel):
    """Input schema for scheduling a renewal or compliance calendar reminder."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=200)
    due_date: date
    attendee_email: EmailStr
    notes: str | None = Field(default=None, max_length=1000)
    related_document_ids: list[uuid.UUID] = Field(default_factory=list, max_length=20)


class ScheduleCalendarReminderTool(BaseTool[ScheduleCalendarReminderInput]):
    """Approval-gated side-effect tool scheduling a calendar reminder event."""

    name = "schedule_calendar_reminder"
    description = (
        "Schedule an organization calendar reminder for a contract renewal or compliance deadline. "
        "Requires human approval."
    )
    risk_level = ToolRiskLevel.HIGH_IMPACT
    required_permission = Permission.TOOLS_EXECUTE
    requires_approval = True

    @property
    def input_model(self) -> type[ScheduleCalendarReminderInput]:
        return ScheduleCalendarReminderInput

    async def run(
        self,
        params: ScheduleCalendarReminderInput,
        ctx: ToolExecutionContext,
    ) -> dict[str, Any]:
        reminder_id = f"CAL-{uuid.uuid4().hex[:10].upper()}"
        audit = AuditService(session=ctx.session, tenant=ctx.tenant)
        audit.record(
            action="tool.calendar_reminder_scheduled",
            resource_type="calendar_reminder",
            resource_id=reminder_id,
            details={
                "due_date": params.due_date.isoformat(),
                "attendee_domain": str(params.attendee_email).split("@")[-1],
                "related_document_count": len(params.related_document_ids),
            },
        )
        await ctx.session.flush()
        return {
            "reminder_id": reminder_id,
            "status": "scheduled",
            "title": params.title,
            "due_date": params.due_date.isoformat(),
            "attendee_email": str(params.attendee_email),
            "related_document_ids": [str(doc_id) for doc_id in params.related_document_ids],
            "organization_id": str(ctx.tenant.organization_id),
        }


def default_tool_registry(
    *,
    metrics: MetricsCollector | None = None,
    global_allowlist: set[str] | None = None,
) -> ToolRegistry:
    """Build the default enterprise tool registry."""
    return ToolRegistry(
        [
            SearchKnowledgeBaseTool(),
            ListDocumentsTool(),
            AnalyzeExpiringContractsTool(),
            DraftEmailNotificationTool(),
            CreateComplianceTicketTool(),
            SendExternalNotificationTool(),
            ScheduleCalendarReminderTool(),
        ],
        metrics=metrics,
        global_allowlist=global_allowlist,
    )
