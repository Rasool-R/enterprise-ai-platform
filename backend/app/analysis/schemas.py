"""Pydantic schemas for structured contract expiry analysis and proposal comparison."""

import uuid
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.analysis.dates import CalendarType
from app.rag.schemas import RetrievalMode

ContractExpiryStatus = Literal[
    "expiring_within_window",
    "expired",
    "active_outside_window",
    "undetermined",
]
ExtractionMethod = Literal["deterministic", "llm_validated", "none"]


class EvidenceReference(BaseModel):
    """Exact document and chunk provenance supporting an analytical finding."""

    citation_index: int = 1
    document_id: uuid.UUID
    filename: str
    chunk_id: uuid.UUID
    chunk_index: int
    page_number: int
    section_title: str | None
    char_start: int
    char_end: int
    score: float | None = None
    excerpt: str


class AnalysisUsageSummary(BaseModel):
    """Token and estimated USD cost accounting for an analytical operation."""

    embedding_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class ContractExpiryAnalysisRequest(BaseModel):
    """Request parameters for scanning tenant contracts against an expiration window."""

    window_days: int = Field(default=90, ge=1, le=730)
    reference_date: date | None = None
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    include_non_expiring: bool = True
    use_llm_fallback: bool = True


class ContractExpiryRecord(BaseModel):
    """Validated structured expiration record for a single organization document."""

    document_id: uuid.UUID
    filename: str
    status: ContractExpiryStatus
    extraction_method: ExtractionMethod
    contract_reference: str | None = None
    expiry_date_gregorian: date | None = None
    expiry_date_shamsi: str | None = None
    source_calendar: CalendarType | None = None
    raw_date_text: str | None = None
    days_until_expiry: int | None = None
    renewal_notice_days: int | None = None
    owner_email: str | None = None
    evidence: EvidenceReference | None = None
    notes: str | None = None


class ContractExpiryAnalysisResponse(BaseModel):
    """Structured report of contract expiration statuses with verifiable evidence."""

    reference_date: date
    window_days: int
    total_documents_scanned: int
    expiring_count: int
    expired_count: int
    active_outside_window_count: int
    undetermined_count: int
    contracts: list[ContractExpiryRecord]
    prompt_id: str | None = None
    prompt_version: str | None = None
    usage: AnalysisUsageSummary
    latency_ms: float


class ProposalComparisonRequest(BaseModel):
    """Request payload for comparing multiple uploaded proposals across explicit criteria."""

    document_ids: list[uuid.UUID] = Field(min_length=2, max_length=10)
    criteria: list[str] = Field(min_length=1, max_length=10)
    top_k_per_criterion: int = Field(default=3, ge=1, le=10)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    retrieval_mode: RetrievalMode | None = None
    use_reranker: bool | None = None

    @field_validator("criteria")
    @classmethod
    def clean_criteria(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            item = raw.strip()
            if len(item) < 2:
                raise ValueError("Each criterion must contain at least 2 characters.")
            key = item.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(item)
        if not cleaned:
            raise ValueError("At least one valid criterion is required.")
        return cleaned


class ProposalCriterionAssessment(BaseModel):
    """Grounded finding and citations for one proposal evaluated on one criterion."""

    document_id: uuid.UUID
    filename: str
    criterion: str
    assessment: str
    key_value: str | None = None
    grounded: bool
    insufficient_evidence: bool
    citations: list[EvidenceReference]


class ProposalDocumentComparison(BaseModel):
    """Aggregated criterion evaluations for one proposal document."""

    document_id: uuid.UUID
    filename: str
    grounded_criteria_count: int
    insufficient_evidence_count: int
    assessments: list[ProposalCriterionAssessment]


class CriterionComparisonRow(BaseModel):
    """Cross-document matrix row comparing all proposals on a single criterion."""

    criterion: str
    entries: list[ProposalCriterionAssessment]


class ProposalComparisonResponse(BaseModel):
    """Complete evidence-backed cross-document proposal comparison report."""

    criteria: list[str]
    retrieval_mode: RetrievalMode
    reranked: bool
    documents: list[ProposalDocumentComparison]
    criteria_matrix: list[CriterionComparisonRow]
    prompt_id: str
    prompt_version: str
    usage: AnalysisUsageSummary
    latency_ms: float
