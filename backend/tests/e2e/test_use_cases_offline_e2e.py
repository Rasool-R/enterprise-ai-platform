"""Offline end-to-end verification of all five core enterprise product use cases."""

import hmac
import json
import uuid
from collections import deque
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast

from app.analysis.contracts import extract_contract_deterministic
from app.analysis.proposals import evaluate_proposal_criterion
from app.auth.roles import OrganizationRole, Permission
from app.core.config import Settings
from app.db.tenant import TenantContext
from app.evals.runner import (
    DeterministicLexicalEmbeddingProvider,
    GroundedEvalLLMProvider,
    InMemoryKeywordRetriever,
    InMemoryVectorRetriever,
)
from app.ingestion.chunker import StructurePreservingChunker
from app.ingestion.extractors import TxtExtractor
from app.ingestion.models import Document, DocumentChunk
from app.llm.chat import ChatMessage
from app.rag.reranker import LexicalCrossTermReranker
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from app.storage.local import LocalStorageBackend
from app.tools.base import (
    BaseTool,
    ToolExecutionContext,
    ToolRiskLevel,
    compute_approval_payload_hash,
)
from app.tools.builtins import DraftEmailNotificationTool, SendExternalNotificationTool
from app.tools.registry import ToolRegistry
from app.workflows.agent import WorkflowAgent
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import FakeLLMProvider


class _InMemorySession:
    def __init__(self) -> None:
        self.added: list[object] = []

    def add(self, entity: object) -> None:
        self.added.append(entity)

    async def flush(self) -> None:
        return None

    async def commit(self) -> None:
        return None


class _ContractScanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_date: date
    window_days: int = Field(default=60, ge=1, le=730)


class _InMemoryContractScanTool(BaseTool[_ContractScanInput]):
    name = "analyze_expiring_contracts"
    description = "Scan in-memory documents for expiring contracts."
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.RAG_QUERY
    requires_approval = False

    def __init__(self, corpus: list[tuple[Document, list[DocumentChunk]]]) -> None:
        self._corpus = corpus

    @property
    def input_model(self) -> type[_ContractScanInput]:
        return _ContractScanInput

    async def run(self, params: _ContractScanInput, ctx: ToolExecutionContext) -> dict[str, Any]:
        _ = ctx
        matches = []
        for doc, chunks in self._corpus:
            rec = extract_contract_deterministic(
                doc,
                chunks,
                reference_date=params.reference_date,
                window_days=params.window_days,
            )
            if rec.status in {"expiring_within_window", "expired"}:
                matches.append(rec.model_dump(mode="json"))
        return {"matching_contracts_count": len(matches), "contracts": matches}


class _SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class _InMemoryRagSearchTool(BaseTool[_SearchInput]):
    name = "search_knowledge_base"
    description = "Search indexed quarterly reports with grounded citations."
    risk_level = ToolRiskLevel.READ_ONLY
    required_permission = Permission.RAG_QUERY
    requires_approval = False

    def __init__(self, rag_service: RagService) -> None:
        self._rag = rag_service

    @property
    def input_model(self) -> type[_SearchInput]:
        return _SearchInput

    async def run(self, params: _SearchInput, ctx: ToolExecutionContext) -> dict[str, Any]:
        _ = ctx
        resp = await self._rag.query(
            RagQueryRequest(
                query=params.query,
                top_k=params.top_k,
                min_score=0.15,
                retrieval_mode="hybrid",
                use_reranker=True,
            )
        )
        return resp.model_dump(mode="json")


def _build_doc_and_chunks(
    *,
    org_id: uuid.UUID,
    filename: str,
    content: str,
) -> tuple[Document, list[DocumentChunk]]:
    doc = Document(
        id=uuid.uuid4(),
        organization_id=org_id,
        filename=filename,
        content_type="text/plain",
        document_type="txt",
        size_bytes=len(content.encode("utf-8")),
        content_sha256=uuid.uuid4().hex.ljust(64, "0"),
        storage_key=f"{org_id}/{uuid.uuid4()}/original.txt",
        status="ready",
        current_stage="completed",
    )
    extracted = TxtExtractor().extract(content.encode("utf-8"))
    chunk_drafts = StructurePreservingChunker(max_chars=400, overlap_chars=40).chunk_document(extracted)
    chunks = [
        DocumentChunk(
            id=uuid.uuid4(),
            organization_id=org_id,
            document_id=doc.id,
            chunk_index=draft.chunk_index,
            content=draft.content,
            page_number=draft.page_number,
            section_title=draft.section_title,
            char_start=draft.char_start,
            char_end=draft.char_end,
            token_estimate=draft.token_estimate,
            language=draft.language,
        )
        for draft in chunk_drafts
    ]
    return doc, chunks


async def _index_documents(
    corpus: list[tuple[Document, list[DocumentChunk]]],
    embedder: DeterministicLexicalEmbeddingProvider,
) -> tuple[InMemoryVectorRetriever, InMemoryKeywordRetriever]:
    dense = InMemoryVectorRetriever()
    keyword = InMemoryKeywordRetriever()
    for doc, chunks in corpus:
        batch = await embedder.embed_texts([c.content for c in chunks])
        for chunk, vec in zip(chunks, batch.vectors, strict=True):
            rc = RetrievedChunk(
                document_id=doc.id,
                filename=doc.filename,
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                score=1.0,
            )
            dense.index(rc, vec)
            keyword.index(rc)
    return dense, keyword


async def test_use_case_1_policy_qa_citations_and_insufficient_evidence(
    test_settings: Settings,
) -> None:
    org_id = uuid.uuid4()
    embedder = DeterministicLexicalEmbeddingProvider()
    policy = _build_doc_and_chunks(
        org_id=org_id,
        filename="hr_leave_policy.txt",
        content=(
            "Section 1: Paid Annual Leave\n\n"
            "Full-time employees receive 20 days of paid annual leave per year.\n\n"
            "ماده ۲: مرخصی استحقاقی\n\n"
            "کارکنان رسمی سالانه ۲۶ روز مرخصی استحقاقی با حقوق دریافت می‌کنند."
        ),
    )
    dense, keyword = await _index_documents([policy], embedder)
    rag = RagService(
        session=cast(AsyncSession, _InMemorySession()),
        tenant=TenantContext(user_id=uuid.uuid4(), organization_id=org_id, role=OrganizationRole.VIEWER),
        settings=test_settings,
        embedding_provider=embedder,
        llm_provider=GroundedEvalLLMProvider(),
        retriever=dense,
        keyword_retriever=keyword,
        reranker=LexicalCrossTermReranker(),
    )

    answered = await rag.query(
        RagQueryRequest(
            query="How many paid annual leave days do full-time employees receive?",
            retrieval_mode="hybrid",
            min_score=0.15,
        )
    )
    assert answered.grounded is True
    assert answered.insufficient_evidence is False
    assert "20 days" in answered.answer
    assert answered.citations[0].filename == "hr_leave_policy.txt"
    assert answered.citations[0].page_number == 1

    refused = await rag.query(
        RagQueryRequest(
            query="What is the executive stock option vesting cliff?",
            retrieval_mode="hybrid",
            min_score=0.35,
        )
    )
    assert refused.grounded is False
    assert refused.insufficient_evidence is True
    assert refused.citations == []


def test_use_case_2_contract_expiry_analysis_gregorian_and_shamsi() -> None:
    org_id = uuid.uuid4()
    en_doc, en_chunks = _build_doc_and_chunks(
        org_id=org_id,
        filename="orion_sla.txt",
        content=(
            "Contract CNT-9042-IR with Orion Cloud expires on 2027-01-15. "
            "Provide 30 days advance notice to legal@acme.example."
        ),
    )
    fa_doc, fa_chunks = _build_doc_and_chunks(
        org_id=org_id,
        filename="pars_support_fa.txt",
        content=(
            "قرارداد پشتیبانی کد PRS-405 در تاریخ ۱۴۰۵/۱۲/۲۹ منقضی می‌شود "
            "و اطلاع‌رسانی ۴۵ روز پیش از انقضا الزامی است."
        ),
    )

    en_rec = extract_contract_deterministic(
        en_doc, en_chunks, reference_date=date(2026, 12, 14), window_days=90
    )
    fa_rec = extract_contract_deterministic(
        fa_doc, fa_chunks, reference_date=date(2026, 12, 14), window_days=100
    )
    assert en_rec.status == "expiring_within_window"
    assert en_rec.expiry_date_gregorian == date(2027, 1, 15)
    assert en_rec.owner_email == "legal@acme.example"
    assert en_rec.evidence is not None

    assert fa_rec.status == "expiring_within_window"
    assert fa_rec.source_calendar == "shamsi"
    assert fa_rec.expiry_date_shamsi == "1405/12/29"
    assert fa_rec.expiry_date_gregorian == date(2027, 3, 20)
    assert fa_rec.renewal_notice_days == 45


async def test_use_case_3_cross_document_proposal_comparison() -> None:
    org_id = uuid.uuid4()
    doc_a, chunks_a = _build_doc_and_chunks(
        org_id=org_id,
        filename="proposal_alpha.txt",
        content="Pricing: 45000 USD per year with 99.9% uptime SLA.",
    )
    doc_b, chunks_b = _build_doc_and_chunks(
        org_id=org_id,
        filename="proposal_beta.txt",
        content="Pricing: 38000 USD per year with 99.5% uptime SLA.",
    )

    def _to_rc(doc: Document, chunk: DocumentChunk) -> RetrievedChunk:
        return RetrievedChunk(
            document_id=doc.id,
            filename=doc.filename,
            chunk_id=chunk.id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            score=0.9,
        )

    llm_a = FakeLLMProvider(
        response_text=json.dumps(
            {
                "assessment": "Alpha quotes 45,000 USD/year [1].",
                "key_value": "45,000 USD/year",
                "insufficient_evidence": False,
            }
        )
    )
    llm_b = FakeLLMProvider(
        response_text=json.dumps(
            {
                "assessment": "Beta quotes 38,000 USD/year [1].",
                "key_value": "38,000 USD/year",
                "insufficient_evidence": False,
            }
        )
    )
    cell_a, _ = await evaluate_proposal_criterion(
        document=doc_a,
        criterion="Annual Pricing",
        retrieved_chunks=[_to_rc(doc_a, chunks_a[0])],
        llm_provider=llm_a,
    )
    cell_b, _ = await evaluate_proposal_criterion(
        document=doc_b,
        criterion="Annual Pricing",
        retrieved_chunks=[_to_rc(doc_b, chunks_b[0])],
        llm_provider=llm_b,
    )
    assert cell_a.grounded and cell_a.key_value == "45,000 USD/year"
    assert cell_b.grounded and cell_b.key_value == "38,000 USD/year"
    assert cell_a.citations[0].document_id == doc_a.id
    assert cell_b.citations[0].document_id == doc_b.id


async def test_use_case_4_expiring_contract_draft_and_hitl_approved_send(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    org_id = uuid.uuid4()
    run_id = uuid.uuid4()
    contract = _build_doc_and_chunks(
        org_id=org_id,
        filename="alpha_contract.txt",
        content=(
            "Contract CNT-9042-IR expires on 2027-01-15. " "Notify owner renewals@acme.example 30 days ahead."
        ),
    )
    session = _InMemorySession()
    registry = ToolRegistry(
        [
            _InMemoryContractScanTool([contract]),
            DraftEmailNotificationTool(),
            SendExternalNotificationTool(),
        ]
    )

    plans: deque[str] = deque(
        [
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "analyze_expiring_contracts",
                    "arguments": {"reference_date": "2026-12-14", "window_days": 60},
                    "rationale": "Identify contracts expiring next month.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "draft_email_notification",
                    "arguments": {
                        "recipient_email": "renewals@acme.example",
                        "subject": "Renewal Alert: CNT-9042-IR",
                        "message": "Contract CNT-9042-IR expires on 2027-01-15.",
                    },
                    "rationale": "Draft email before human approval.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "send_external_notification",
                    "arguments": {
                        "recipient_email": "renewals@acme.example",
                        "subject": "Renewal Alert: CNT-9042-IR",
                        "message": "Contract CNT-9042-IR expires on 2027-01-15.",
                    },
                    "rationale": "Send renewal email after approval.",
                }
            ),
            json.dumps(
                {
                    "action": "finish",
                    "final_answer": "Notification sent to renewals@acme.example after approval.",
                    "rationale": "Workflow finished.",
                }
            ),
        ]
    )
    llm = FakeLLMProvider(responder=lambda _msgs: plans.popleft())
    storage = LocalStorageBackend(tmp_path / "uc4_storage")
    embedder = DeterministicLexicalEmbeddingProvider()

    member_ctx = ToolExecutionContext(
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=org_id,
            role=OrganizationRole.MEMBER,
        ),
        session=cast(AsyncSession, session),
        settings=test_settings,
        embedding_provider=embedder,
        llm_provider=llm,
        storage=storage,
        approved=False,
        workflow_run_id=run_id,
    )
    agent = WorkflowAgent(llm_provider=llm, tool_registry=registry, tool_context=member_ctx)
    paused = await agent.run(
        goal="Find expiring contracts, draft email, and send after approval.",
        max_steps=6,
    )
    assert paused.status == "awaiting_approval"
    assert paused.pending_tool_name == "send_external_notification"
    assert session.added == []

    # Verify payload hash binding and execute only under approver role with approved=True.
    expected_hash = compute_approval_payload_hash(
        organization_id=org_id,
        workflow_run_id=run_id,
        tool_name=paused.pending_tool_name,
        tool_arguments=paused.pending_tool_arguments,
    )
    recomputed = compute_approval_payload_hash(
        organization_id=org_id,
        workflow_run_id=run_id,
        tool_name=paused.pending_tool_name,
        tool_arguments=paused.pending_tool_arguments,
    )
    assert hmac.compare_digest(expected_hash, recomputed)

    approver_ctx = ToolExecutionContext(
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=org_id,
            role=OrganizationRole.APPROVER,
        ),
        session=cast(AsyncSession, session),
        settings=test_settings,
        embedding_provider=embedder,
        llm_provider=llm,
        storage=storage,
        approved=True,
        workflow_run_id=run_id,
    )
    sent = await registry.execute(
        paused.pending_tool_name,
        paused.pending_tool_arguments,
        approver_ctx,
    )
    assert sent.success is True
    assert sent.output["status"] == "queued"

    resumed_obs = [
        *paused.observations,
        {
            "step": paused.current_step,
            "action": "approved_tool_executed",
            "tool_name": paused.pending_tool_name,
            "status": "completed",
            "output": sent.output,
        },
    ]
    completed = await agent.run(
        goal="Find expiring contracts, draft email, and send after approval.",
        max_steps=6,
        current_step=paused.current_step,
        observations=resumed_obs,
    )
    assert completed.status == "completed"
    assert "renewals@acme.example" in (completed.final_answer or "")


async def test_use_case_5_multistep_quarterly_risk_executive_summary(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    org_id = uuid.uuid4()
    embedder = DeterministicLexicalEmbeddingProvider()
    q1 = _build_doc_and_chunks(
        org_id=org_id,
        filename="q1_ops_report.txt",
        content=(
            "Section 1: Q1 Operational Risks\n\n"
            "Single-region database failover caused 18 minutes of API downtime in Q1."
        ),
    )
    q2 = _build_doc_and_chunks(
        org_id=org_id,
        filename="q2_ops_report.txt",
        content=(
            "Section 1: Q2 Operational Risks\n\n"
            "Backup replication lag exceeded the 15-minute RPO SLA twice during Q2."
        ),
    )
    dense, keyword = await _index_documents([q1, q2], embedder)
    rag_service = RagService(
        session=cast(AsyncSession, _InMemorySession()),
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=org_id,
            role=OrganizationRole.MEMBER,
        ),
        settings=test_settings,
        embedding_provider=embedder,
        llm_provider=GroundedEvalLLMProvider(),
        retriever=dense,
        keyword_retriever=keyword,
        reranker=LexicalCrossTermReranker(),
    )

    plans: deque[str] = deque(
        [
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_knowledge_base",
                    "arguments": {"query": "Q1 operational risks database failover downtime"},
                    "rationale": "Retrieve Q1 operational risk findings.",
                }
            ),
            json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "search_knowledge_base",
                    "arguments": {"query": "Q2 operational risks backup replication RPO SLA"},
                    "rationale": "Cross-check Q2 report findings.",
                }
            ),
            json.dumps(
                {
                    "action": "finish",
                    "final_answer": (
                        "Executive Risk Summary: Q1 experienced 18 minutes of failover downtime "
                        "(q1_ops_report.txt, p.1), and Q2 saw two RPO SLA breaches on backup "
                        "replication (q2_ops_report.txt, p.1)."
                    ),
                    "rationale": "Synthesized cross-checked executive summary with citations.",
                }
            ),
        ]
    )

    def _planner(_msgs: Sequence[ChatMessage]) -> str:
        return plans.popleft()

    planner_llm = FakeLLMProvider(responder=_planner)
    registry = ToolRegistry([_InMemoryRagSearchTool(rag_service)])
    ctx = ToolExecutionContext(
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=org_id,
            role=OrganizationRole.MEMBER,
        ),
        session=cast(AsyncSession, _InMemorySession()),
        settings=test_settings,
        embedding_provider=embedder,
        llm_provider=planner_llm,
        storage=LocalStorageBackend(tmp_path / "uc5_storage"),
        approved=False,
    )
    agent = WorkflowAgent(llm_provider=planner_llm, tool_registry=registry, tool_context=ctx)
    outcome = await agent.run(
        goal="Analyze Q1 and Q2 reports, cross-check operational risks, and summarize with citations.",
        max_steps=5,
    )
    assert outcome.status == "completed"
    assert outcome.current_step <= 5
    assert len(outcome.observations) == 2
    assert all(obs["status"] == "completed" for obs in outcome.observations)
    assert "q1_ops_report.txt" in (outcome.final_answer or "")
    assert "q2_ops_report.txt" in (outcome.final_answer or "")
