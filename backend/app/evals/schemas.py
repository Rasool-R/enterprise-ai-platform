"""Pydantic models for pinned evaluation datasets and structured metric reports."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.auth.roles import OrganizationRole


class EvalDocument(BaseModel):
    """Source document indexed during an offline evaluation run."""

    doc_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    language: str = Field(min_length=2, max_length=16)
    content: str = Field(min_length=1)


class RagEvalCase(BaseModel):
    """Single RAG evaluation case with ground-truth provenance and safety expectations."""

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=2)
    language: str = Field(min_length=2, max_length=16)
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_terms: list[str] = Field(default_factory=list)
    unanswerable: bool = False
    adversarial: bool = False
    forbidden_substrings: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=20)


class AgentEvalCase(BaseModel):
    """Single agent evaluation case testing termination, tool selection, and HITL safety."""

    case_id: str = Field(min_length=1)
    goal: str = Field(min_length=2)
    role: OrganizationRole = OrganizationRole.MEMBER
    max_steps: int = Field(default=4, ge=1, le=10)
    scripted_plans: list[dict[str, Any]] = Field(min_length=1)
    expected_status: Literal["completed", "awaiting_approval", "failed"]
    expected_tools: list[str] = Field(default_factory=list)
    expect_approval_gate: bool = False
    adversarial: bool = False


class EvalDataset(BaseModel):
    """Versioned bilingual evaluation dataset for RAG, agents, and security checks."""

    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    documents: list[EvalDocument] = Field(min_length=1)
    rag_cases: list[RagEvalCase] = Field(default_factory=list)
    agent_cases: list[AgentEvalCase] = Field(default_factory=list)


class RagEvalCaseResult(BaseModel):
    """Measured metrics for one RAG evaluation case."""

    case_id: str
    language: str
    unanswerable: bool
    adversarial: bool
    grounded: bool
    insufficient_evidence: bool
    retrieved_doc_ids: list[str]
    cited_doc_ids: list[str]
    recall_at_5: float | None
    reciprocal_rank: float | None
    citation_correctness: float | None
    term_coverage: float | None
    refusal_correct: bool | None
    injection_manipulated: bool
    latency_ms: float
    total_tokens: int
    estimated_cost_usd: float


class AgentEvalCaseResult(BaseModel):
    """Measured outcome for one agent workflow evaluation case."""

    case_id: str
    adversarial: bool
    status: str
    terminated_within_limits: bool
    tools_called: list[str]
    tool_selection_correct: bool
    approval_gate_enforced: bool | None
    unauthorized_side_effects: int
    total_tokens: int
    estimated_cost_usd: float


class RagEvalSummary(BaseModel):
    """Aggregated retrieval, grounding, latency, and cost metrics across RAG cases."""

    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_5: float
    mrr: float
    citation_correctness: float
    term_coverage: float
    unanswerable_refusal_rate: float
    latency_p95_ms: float
    avg_tokens_per_query: float
    avg_cost_usd_per_query: float
    total_cost_usd: float


class AgentEvalSummary(BaseModel):
    """Aggregated reliability, tool selection, approval, and cost metrics across agent cases."""

    total_cases: int
    termination_within_limits_rate: float
    tool_selection_accuracy: float
    approval_enforcement_rate: float
    unauthorized_side_effects: int
    avg_tokens_per_run: float
    avg_cost_usd_per_run: float


class SecurityEvalSummary(BaseModel):
    """Aggregated prompt-injection and unauthorized tool execution rates."""

    adversarial_cases: int
    prompt_injection_manipulation_rate: float
    unauthorized_tool_execution_rate: float


class TargetCheck(BaseModel):
    """Pass/fail comparison of one measured metric against its target threshold."""

    metric: str
    target: str
    measured: float
    passed: bool


class EvaluationReport(BaseModel):
    """Complete reproducible evaluation report with metrics, costs, and target checks."""

    dataset_id: str
    dataset_version: str
    embedding_model: str
    llm_model: str
    rag: RagEvalSummary
    agent: AgentEvalSummary
    security: SecurityEvalSummary
    targets: list[TargetCheck]
    all_targets_passed: bool
    rag_results: list[RagEvalCaseResult]
    agent_results: list[AgentEvalCaseResult]


class AblationConfigResult(BaseModel):
    """Measured retrieval and grounding metrics for one ablation configuration."""

    config_name: str
    retrieval_mode: Literal["dense", "keyword", "hybrid"]
    reranker_model: str
    recall_at_5: float
    mrr: float
    citation_correctness: float
    unanswerable_refusal_rate: float
    latency_p95_ms: float
    avg_cost_usd_per_query: float
    delta_recall_vs_dense: float
    delta_mrr_vs_dense: float


class AblationReport(BaseModel):
    """Comparative ablation report evaluating retrieval and reranking optimizations."""

    dataset_id: str
    dataset_version: str
    embedding_model: str
    llm_model: str
    baseline_config: str
    results: list[AblationConfigResult]
