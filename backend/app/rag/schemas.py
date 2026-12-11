"""Pydantic request and response schemas for grounded RAG and multi-turn queries."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RetrievalMode = Literal["dense", "keyword", "hybrid"]


class RagQueryRequest(BaseModel):
    """Input payload for a single-turn or conversation-backed tenant RAG question."""

    query: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    retrieval_mode: RetrievalMode | None = None
    use_reranker: bool | None = None
    conversation_id: uuid.UUID | None = None
    rewrite_followup: bool | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")
        return cleaned


class RagCitation(BaseModel):
    """Verifiable provenance pointer linking an answer marker to a document chunk."""

    citation_index: int
    document_id: uuid.UUID
    filename: str
    chunk_id: uuid.UUID
    chunk_index: int
    page_number: int
    section_title: str | None
    char_start: int
    char_end: int
    score: float
    excerpt: str


class RagUsageSummary(BaseModel):
    """Combined embedding, rewrite, and LLM token/cost accounting for one RAG call."""

    embedding_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class RagQueryResponse(BaseModel):
    """Citation-grounded answer payload with prompt provenance and memory metadata."""

    answer: str
    grounded: bool
    insufficient_evidence: bool
    citations: list[RagCitation]
    retrieved_chunks_count: int
    retrieval_mode: RetrievalMode = "dense"
    reranked: bool = False
    conversation_id: uuid.UUID | None = None
    rewritten_query: str | None = None
    prompt_id: str = "rag_grounded_qa"
    prompt_version: str = "1.0.0"
    context_tokens_used: int = 0
    model: str | None
    embedding_model: str
    usage: RagUsageSummary
    latency_ms: float
