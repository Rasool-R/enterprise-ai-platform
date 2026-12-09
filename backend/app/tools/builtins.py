"""Built-in enterprise read-only and approval-gated side-effect tools."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.auth.roles import Permission
from app.core.metrics import MetricsCollector
from app.ingestion.models import DocumentStatus
from app.ingestion.repository import DocumentRepository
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
    description = (
        "Search the organization's indexed documents and return a citation-grounded answer."
    )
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
    description = (
        "Create a tracked compliance or renewal follow-up ticket. Requires human approval."
    )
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


def default_tool_registry(*, metrics: MetricsCollector | None = None) -> ToolRegistry:
    """Build the default enterprise tool registry."""
    return ToolRegistry(
        [
            SearchKnowledgeBaseTool(),
            ListDocumentsTool(),
            CreateComplianceTicketTool(),
            SendExternalNotificationTool(),
        ],
        metrics=metrics,
    )
