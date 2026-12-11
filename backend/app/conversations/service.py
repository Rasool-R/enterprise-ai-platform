"""Service managing tenant- and user-scoped conversation lifecycle and deletion."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations.models import Conversation, ConversationMessage
from app.conversations.repository import ConversationMessageRepository, ConversationRepository
from app.conversations.schemas import (
    ConversationCreateRequest,
    ConversationDeletionResponse,
    ConversationDetailResponse,
    ConversationMessageResponse,
    ConversationResponse,
)
from app.core.exceptions import NotFoundError
from app.db.tenant import TenantContext
from app.tenants.audit import AuditService


def _to_message_response(msg: ConversationMessage) -> ConversationMessageResponse:
    return ConversationMessageResponse(
        id=msg.id,
        conversation_id=msg.conversation_id,
        sequence_number=msg.sequence_number,
        role=msg.role,
        content=msg.content,
        rewritten_query=msg.rewritten_query,
        citations=list(msg.citations),
        grounded=msg.grounded,
        prompt_id=msg.prompt_id,
        prompt_version=msg.prompt_version,
        token_count=msg.token_count,
        estimated_cost_usd=msg.estimated_cost_usd,
        created_at=msg.created_at,
    )


def _to_conversation_response(conv: Conversation) -> ConversationResponse:
    return ConversationResponse(
        id=conv.id,
        organization_id=conv.organization_id,
        user_id=conv.user_id,
        title=conv.title,
        summary=conv.summary,
        summarized_message_count=conv.summarized_message_count,
        total_tokens_used=conv.total_tokens_used,
        total_cost_usd=conv.total_cost_usd,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


class ConversationService:
    """CRUD service for private per-user multi-turn conversations inside a tenant."""

    def __init__(self, *, session: AsyncSession, tenant: TenantContext) -> None:
        self._session = session
        self._tenant = tenant
        self._repo = ConversationRepository(session=session, tenant=tenant)
        self._msg_repo = ConversationMessageRepository(session=session, tenant=tenant)
        self._audit = AuditService(session=session, tenant=tenant)

    async def create_conversation(
        self,
        payload: ConversationCreateRequest,
    ) -> ConversationResponse:
        """Create a new conversation owned by the caller in the active organization."""
        conv = Conversation(
            id=uuid.uuid4(),
            organization_id=self._tenant.organization_id,
            user_id=self._tenant.user_id,
            title=payload.title or "New Conversation",
            summary=None,
            summarized_message_count=0,
            total_tokens_used=0,
            total_cost_usd=0.0,
        )
        self._repo.add(conv)
        self._audit.record(
            action="conversation.created",
            resource_type="conversation",
            resource_id=conv.id,
            details={},
        )
        await self._session.commit()
        await self._session.refresh(conv)
        return _to_conversation_response(conv)

    async def list_conversations(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ConversationResponse]:
        """List conversations owned by the active user within the active organization."""
        rows = await self._repo.list_owned(limit=limit, offset=offset)
        return [_to_conversation_response(item) for item in rows]

    async def get_conversation(
        self,
        conversation_id: uuid.UUID,
        *,
        message_limit: int = 200,
    ) -> ConversationDetailResponse:
        """Return conversation metadata and its ordered messages for the owner user."""
        conv = await self._repo.get_owned_by_id(conversation_id)
        if conv is None:
            raise NotFoundError("Conversation not found.")
        messages = await self._msg_repo.list_for_conversation(
            conv.id,
            limit=message_limit,
        )
        base = _to_conversation_response(conv)
        return ConversationDetailResponse(
            **base.model_dump(),
            messages=[_to_message_response(m) for m in messages],
        )

    async def delete_conversation(
        self,
        conversation_id: uuid.UUID,
    ) -> ConversationDeletionResponse:
        """Delete a user-owned conversation and cascade all persisted messages."""
        conv = await self._repo.get_owned_by_id(conversation_id)
        if conv is None:
            raise NotFoundError("Conversation not found.")
        msg_count = await self._msg_repo.count_for_conversation(conv.id)
        await self._session.delete(conv)
        self._audit.record(
            action="conversation.deleted",
            resource_type="conversation",
            resource_id=conversation_id,
            details={"messages_deleted": msg_count},
        )
        await self._session.commit()
        return ConversationDeletionResponse(
            conversation_id=conversation_id,
            deleted=True,
            messages_deleted=msg_count,
        )
