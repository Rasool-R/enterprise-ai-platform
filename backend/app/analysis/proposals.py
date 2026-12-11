"""Cross-document proposal comparison engine with per-criterion evidence verification."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.analysis.schemas import EvidenceReference, ProposalCriterionAssessment
from app.ingestion.models import Document
from app.ingestion.normalizer import detect_language, normalize_text
from app.llm.chat import ChatMessage, LLMProvider
from app.prompts.registry import get_prompt
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_TOKEN,
    extract_cited_indices,
    insufficient_evidence_message,
)
from app.rag.retriever import RetrievedChunk

PROPOSAL_COMPARISON_PROMPT_ID = "proposal_comparison"

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_EXCERPT_CHARS = 240


@dataclass(frozen=True, slots=True)
class CriterionCellUsage:
    """LLM token and USD cost incurred while evaluating one (proposal, criterion) cell."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


def _excerpt(text: str) -> str:
    if len(text) <= _MAX_EXCERPT_CHARS:
        return text
    return f"{text[: _MAX_EXCERPT_CHARS - 3].rstrip()}..."


def _to_evidence_ref(citation_index: int, chunk: RetrievedChunk) -> EvidenceReference:
    return EvidenceReference(
        citation_index=citation_index,
        document_id=chunk.document_id,
        filename=chunk.filename,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        section_title=chunk.section_title,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        score=chunk.score,
        excerpt=_excerpt(chunk.content),
    )


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    candidate = raw_text.strip()
    fence = _CODE_FENCE_RE.search(candidate)
    if fence is not None:
        candidate = fence.group(1).strip()
    start_idx = candidate.find("{")
    end_idx = candidate.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return None
    try:
        parsed = json.loads(candidate[start_idx : end_idx + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def evaluate_proposal_criterion(
    *,
    document: Document,
    criterion: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    llm_provider: LLMProvider,
) -> tuple[ProposalCriterionAssessment, CriterionCellUsage]:
    """Evaluate one proposal against one criterion strictly from its retrieved chunks."""
    lang = detect_language(normalize_text(criterion))

    if not retrieved_chunks:
        return (
            ProposalCriterionAssessment(
                document_id=document.id,
                filename=document.filename,
                criterion=criterion,
                assessment=insufficient_evidence_message(lang),
                key_value=None,
                grounded=False,
                insufficient_evidence=True,
                citations=[],
            ),
            CriterionCellUsage(),
        )

    template = get_prompt(PROPOSAL_COMPARISON_PROMPT_ID)
    source_blocks: list[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        section_attr = f' section="{chunk.section_title}"' if chunk.section_title else ""
        header = (
            f'<source id="{idx}" filename="{chunk.filename}" '
            f'page="{chunk.page_number}"{section_attr}>'
        )
        source_blocks.append(f"{header}\n{chunk.content}\n</source>")

    messages = [
        ChatMessage(role="system", content=template.system_template),
        ChatMessage(
            role="user",
            content=template.user_template.format(
                filename=document.filename,
                criterion=criterion,
                evidence_text="\n\n".join(source_blocks),
            ),
        ),
    ]
    completion = await llm_provider.complete(messages, temperature=0.0, max_tokens=320)
    usage = CriterionCellUsage(
        prompt_tokens=completion.usage.prompt_tokens,
        completion_tokens=completion.usage.completion_tokens,
        total_tokens=completion.usage.total_tokens,
        estimated_cost_usd=completion.usage.estimated_cost_usd,
    )

    parsed = _parse_json_object(completion.content)
    if parsed is not None:
        raw_assessment = str(parsed.get("assessment") or "").strip()
        raw_key_val = parsed.get("key_value")
        key_value = str(raw_key_val).strip() if raw_key_val is not None else None
        flagged_insufficient = bool(parsed.get("insufficient_evidence")) or (
            raw_assessment.upper().startswith(INSUFFICIENT_EVIDENCE_TOKEN)
        )
    else:
        raw_assessment = completion.content.strip()
        key_value = None
        flagged_insufficient = raw_assessment.upper().startswith(INSUFFICIENT_EVIDENCE_TOKEN)

    cited_indices = (
        []
        if flagged_insufficient
        else extract_cited_indices(raw_assessment, max_index=len(retrieved_chunks))
    )

    if flagged_insufficient or not cited_indices:
        explanation = (
            raw_assessment[len(INSUFFICIENT_EVIDENCE_TOKEN) :].lstrip(" :-\n")
            if raw_assessment.upper().startswith(INSUFFICIENT_EVIDENCE_TOKEN)
            else ""
        )
        return (
            ProposalCriterionAssessment(
                document_id=document.id,
                filename=document.filename,
                criterion=criterion,
                assessment=explanation or insufficient_evidence_message(lang),
                key_value=None,
                grounded=False,
                insufficient_evidence=True,
                citations=[],
            ),
            usage,
        )

    citations = [_to_evidence_ref(idx, retrieved_chunks[idx - 1]) for idx in cited_indices]
    return (
        ProposalCriterionAssessment(
            document_id=document.id,
            filename=document.filename,
            criterion=criterion,
            assessment=raw_assessment,
            key_value=key_value or None,
            grounded=True,
            insufficient_evidence=False,
            citations=citations,
        ),
        usage,
    )
