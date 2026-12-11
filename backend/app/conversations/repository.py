"""Tenant- and owner-scoped repositories for multi-turn conversations and messages."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations.models import Conversation, ConversationMessage
from app.db.repository import TenantScopedRepository
from app.db.tenant import TenantContext


class ConversationRepository(TenantScopedRepository[Conversation]):
    """Repository scoping conversations to both the active organization and owner user."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=Conversation)

    async def get_owned_by_id(self, conversation_id: uuid.UUID) -> Conversation | None:
        """Return a conversation only if it belongs to the active organization and user."""
        stmt = self._base_query().where(
            Conversation.id == conversation_id,
            Conversation.user_id == self._tenant.user_id,
        )
        result = await self._session.scalars(stmt)
        return result.one_or_none()

    async def list_owned(self, *, limit: int = 50, offset: int = 0) -> list[Conversation]:
        """List conversations owned by the active user within the active organization."""
        stmt = (
            self._base_query()
            .where(Conversation.user_id == self._tenant.user_id)
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.scalars(stmt)
        return list(result.all())


class ConversationMessageRepository(TenantScopedRepository[ConversationMessage]):
    """Tenant-scoped repository for ordered messages inside a conversation."""

    def __init__(self, session: AsyncSession, tenant: TenantContext) -> None:
        super().__init__(session=session, tenant=tenant, model=ConversationMessage)

    async def list_for_conversation(
        self,
        conversation_id: uuid.UUID,
        *,
        limit: int = 200,
    ) -> list[ConversationMessage]:
        """Return messages for one conversation ordered by sequence number."""
        stmt = (
            self._base_query()
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.sequence_number.asc())
            .limit(limit)
        )
        result = await self._session.scalars(stmt)
        return list(result.all())

    async def next_sequence_number(self, conversation_id: uuid.UUID) -> int:
        """Return the next monotonic 1-based sequence number for a conversation."""
        stmt = select(func.coalesce(func.max(ConversationMessage.sequence_number), 0)).where(
            ConversationMessage.organization_id == self._tenant.organization_id,
            ConversationMessage.conversation_id == conversation_id,
        )
        current_max = await self._session.scalar(stmt)
        return int(current_max or 0) + 1

    async def count_for_conversation(self, conversation_id: uuid.UUID) -> int:
        """Count persisted messages for one conversation."""
        stmt = select(func.count(ConversationMessage.id)).where(
            ConversationMessage.organization_id == self._tenant.organization_id,
            ConversationMessage.conversation_id == conversation_id,
        )
        count_val = await self._session.scalar(stmt)
        return int(count_val or 0)
