"""Pydantic schemas for multi-turn conversation management and messages."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.rag.schemas import RetrievalMode


class ConversationCreateRequest(BaseModel):
    """Input payload to start a new multi-turn RAG conversation."""

    title: str | None = Field(default=None, max_length=255)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ConversationMessageRequest(BaseModel):
    """Input payload to send a new question inside an existing conversation."""

    query: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    retrieval_mode: RetrievalMode | None = None
    use_reranker: bool | None = None
    rewrite_followup: bool | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")
        return cleaned


class ConversationMessageResponse(BaseModel):
    """Serialized user or grounded assistant message inside a conversation."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    sequence_number: int
    role: str
    content: str
    rewritten_query: str | None
    citations: list[dict[str, Any]]
    grounded: bool | None
    prompt_id: str | None
    prompt_version: str | None
    token_count: int
    estimated_cost_usd: float
    created_at: datetime


class ConversationResponse(BaseModel):
    """Summary metadata for a multi-turn conversation."""

    id: uuid.UUID
    organization_id: uuid.UUID
    user_id: uuid.UUID | None
    title: str
    summary: str | None
    summarized_message_count: int
    total_tokens_used: int
    total_cost_usd: float
    created_at: datetime
    updated_at: datetime


class ConversationDetailResponse(ConversationResponse):
    """Conversation metadata accompanied by its ordered message history."""

    messages: list[ConversationMessageResponse]


class ConversationDeletionResponse(BaseModel):
    """Confirmation payload returned after deleting a conversation."""

    conversation_id: uuid.UUID
    deleted: bool
    messages_deleted: int
