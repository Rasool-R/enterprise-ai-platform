"""Deterministic-first contract expiration extraction with validated LLM fallback."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from app.analysis.dates import (
    CalendarType,
    ParsedDateMatch,
    extract_contract_reference,
    extract_dates_from_text,
    extract_owner_email,
    extract_renewal_notice_days,
    parse_single_date,
)
from app.analysis.schemas import (
    ContractExpiryRecord,
    ContractExpiryStatus,
    EvidenceReference,
    ExtractionMethod,
)
from app.ingestion.models import Document, DocumentChunk
from app.ingestion.normalizer import normalize_text
from app.llm.chat import ChatMessage, LLMProvider
from app.prompts.registry import PromptTemplate, get_prompt

CONTRACT_EXTRACT_PROMPT_ID = "contract_expiry_extract"

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_EXCERPT_CHARS = 240
_CONTRACT_SIGNAL_TERMS: tuple[str, ...] = (
    "contract",
    "agreement",
    "expir",
    "renewal",
    "terminat",
    "term",
    "sla",
    "قرارداد",
    "انقضا",
    "منقضی",
    "تمدید",
    "پیمان",
)


@dataclass(frozen=True, slots=True)
class FallbackUsage:
    """Token and USD cost incurred during optional LLM fallback extraction."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    prompt_id: str | None = None
    prompt_version: str | None = None


def _excerpt(text: str) -> str:
    if len(text) <= _MAX_EXCERPT_CHARS:
        return text
    return f"{text[: _MAX_EXCERPT_CHARS - 3].rstrip()}..."


def _chunk_to_evidence(doc: Document, chunk: DocumentChunk) -> EvidenceReference:
    return EvidenceReference(
        citation_index=1,
        document_id=doc.id,
        filename=doc.filename,
        chunk_id=chunk.id,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        section_title=chunk.section_title,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        score=None,
        excerpt=_excerpt(chunk.content),
    )


def _classify_expiry(
    expiry_date: date | None,
    *,
    reference_date: date,
    window_days: int,
) -> tuple[ContractExpiryStatus, int | None]:
    if expiry_date is None:
        return "undetermined", None
    days_until = (expiry_date - reference_date).days
    if days_until < 0:
        return "expired", days_until
    if days_until <= window_days:
        return "expiring_within_window", days_until
    return "active_outside_window", days_until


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


def _date_supported_by_source(
    *,
    raw_date: str,
    greg_date: date,
    shamsi_date: str,
    source_text: str,
) -> bool:
    """Ensure an LLM-extracted date actually corresponds to text inside the cited chunk."""
    normalized_source = normalize_text(source_text).lower()
    normalized_raw = normalize_text(raw_date).lower()
    if normalized_raw and normalized_raw in normalized_source:
        return True

    shamsi_year, shamsi_month, shamsi_day = shamsi_date.split("/")
    greg_year = f"{greg_date.year:04d}"
    greg_day = str(greg_date.day)
    if greg_year in normalized_source and greg_day in normalized_source:
        return True
    return (
        shamsi_year in normalized_source
        and str(int(shamsi_day)) in normalized_source
        and (
            str(int(shamsi_month)) in normalized_source
            or any(
                month_name in normalized_source
                for month_name in (
                    "فروردین",
                    "اردیبهشت",
                    "خرداد",
                    "تیر",
                    "مرداد",
                    "امرداد",
                    "شهریور",
                    "مهر",
                    "آبان",
                    "آذر",
                    "دی",
                    "بهمن",
                    "اسفند",
                )
            )
        )
    )


def _has_contract_signal(doc: Document, chunks: Sequence[DocumentChunk]) -> bool:
    combined = normalize_text(
        f"{doc.filename}\n" + "\n".join(c.content for c in chunks[:5])
    ).lower()
    return any(term in combined for term in _CONTRACT_SIGNAL_TERMS)


def extract_contract_deterministic(
    doc: Document,
    chunks: Sequence[DocumentChunk],
    *,
    reference_date: date,
    window_days: int,
) -> ContractExpiryRecord:
    """Deterministically parse expiry date, notice window, owner email, and reference code."""
    best_match: tuple[int, DocumentChunk, ParsedDateMatch] | None = None
    renewal_notice_days: int | None = None
    owner_email: str | None = None
    contract_ref: str | None = None

    for chunk in chunks:
        if renewal_notice_days is None:
            renewal_notice_days = extract_renewal_notice_days(chunk.content)
        if owner_email is None:
            owner_email = extract_owner_email(chunk.content)
        if contract_ref is None:
            contract_ref = extract_contract_reference(chunk.content)

        for match in extract_dates_from_text(chunk.content):
            if match.expiry_score <= 0:
                continue
            if best_match is None or match.expiry_score > best_match[0]:
                best_match = (match.expiry_score, chunk, match)

    if best_match is None:
        return ContractExpiryRecord(
            document_id=doc.id,
            filename=doc.filename,
            status="undetermined",
            extraction_method="none",
            contract_reference=contract_ref,
            renewal_notice_days=renewal_notice_days,
            owner_email=owner_email,
            notes="No explicit expiration date found via deterministic parsing.",
        )

    _score, matched_chunk, date_match = best_match
    status_val, days_until = _classify_expiry(
        date_match.gregorian_date,
        reference_date=reference_date,
        window_days=window_days,
    )
    return ContractExpiryRecord(
        document_id=doc.id,
        filename=doc.filename,
        status=status_val,
        extraction_method="deterministic",
        contract_reference=contract_ref,
        expiry_date_gregorian=date_match.gregorian_date,
        expiry_date_shamsi=date_match.shamsi_date,
        source_calendar=date_match.calendar,
        raw_date_text=date_match.raw_text,
        days_until_expiry=days_until,
        renewal_notice_days=renewal_notice_days,
        owner_email=owner_email,
        evidence=_chunk_to_evidence(doc, matched_chunk),
    )


async def extract_contract_with_optional_llm_fallback(
    doc: Document,
    chunks: Sequence[DocumentChunk],
    *,
    reference_date: date,
    window_days: int,
    llm_provider: LLMProvider | None,
    use_llm_fallback: bool,
    explicitly_selected: bool,
) -> tuple[ContractExpiryRecord, FallbackUsage]:
    """Run deterministic extraction first; invoke LLM only when needed and validate output."""
    deterministic = extract_contract_deterministic(
        doc,
        chunks,
        reference_date=reference_date,
        window_days=window_days,
    )
    if (
        deterministic.extraction_method == "deterministic"
        or not use_llm_fallback
        or llm_provider is None
        or not chunks
    ):
        return deterministic, FallbackUsage()

    if not explicitly_selected and not _has_contract_signal(doc, chunks):
        return deterministic, FallbackUsage()

    # Keep prompt compact by selecting up to 6 chunks most likely to contain contract terms.
    ranked_chunks = sorted(
        chunks,
        key=lambda c: (
            -sum(1 for term in _CONTRACT_SIGNAL_TERMS if term in normalize_text(c.content).lower()),
            c.chunk_index,
        ),
    )[:6]
    template: PromptTemplate = get_prompt(CONTRACT_EXTRACT_PROMPT_ID)

    source_blocks = [
        f'<source id="{idx}" page="{c.page_number}">\n{c.content}\n</source>'
        for idx, c in enumerate(ranked_chunks, start=1)
    ]
    messages = [
        ChatMessage(role="system", content=template.system_template),
        ChatMessage(
            role="user",
            content=template.user_template.format(
                filename=doc.filename,
                evidence_text="\n\n".join(source_blocks),
            ),
        ),
    ]
    completion = await llm_provider.complete(messages, temperature=0.0, max_tokens=256)
    usage = FallbackUsage(
        prompt_tokens=completion.usage.prompt_tokens,
        completion_tokens=completion.usage.completion_tokens,
        total_tokens=completion.usage.total_tokens,
        estimated_cost_usd=completion.usage.estimated_cost_usd,
        prompt_id=template.prompt_id,
        prompt_version=template.version,
    )

    parsed_payload = _parse_json_object(completion.content)
    if not parsed_payload or not parsed_payload.get("found"):
        return deterministic, usage

    raw_expiry = parsed_payload.get("expiry_date")
    raw_source_id = parsed_payload.get("source_id")
    raw_calendar = parsed_payload.get("calendar")
    if not isinstance(raw_expiry, str) or not isinstance(raw_source_id, int):
        return deterministic, usage
    if not (1 <= raw_source_id <= len(ranked_chunks)):
        return deterministic, usage

    preferred_cal: CalendarType | None = (
        raw_calendar if raw_calendar in ("gregorian", "shamsi") else None
    )
    validated_date = parse_single_date(raw_expiry, preferred_calendar=preferred_cal)
    if validated_date is None:
        return deterministic, usage

    greg_date, resolved_cal, shamsi_str = validated_date
    cited_chunk = ranked_chunks[raw_source_id - 1]
    if not _date_supported_by_source(
        raw_date=raw_expiry,
        greg_date=greg_date,
        shamsi_date=shamsi_str,
        source_text=cited_chunk.content,
    ):
        rejected = deterministic.model_copy(
            update={
                "notes": "LLM fallback candidate date failed source-grounding verification.",
            }
        )
        return rejected, usage

    notice_days = deterministic.renewal_notice_days
    raw_notice = parsed_payload.get("renewal_notice_days")
    if notice_days is None and isinstance(raw_notice, int) and 1 <= raw_notice <= 365:
        notice_days = raw_notice

    owner_email = deterministic.owner_email
    raw_email = parsed_payload.get("owner_email")
    if owner_email is None and isinstance(raw_email, str) and "@" in raw_email:
        owner_email = raw_email.strip()

    rationale = parsed_payload.get("rationale")
    status_val, days_until = _classify_expiry(
        greg_date,
        reference_date=reference_date,
        window_days=window_days,
    )
    method: ExtractionMethod = "llm_validated"
    record = ContractExpiryRecord(
        document_id=doc.id,
        filename=doc.filename,
        status=status_val,
        extraction_method=method,
        contract_reference=deterministic.contract_reference,
        expiry_date_gregorian=greg_date,
        expiry_date_shamsi=shamsi_str,
        source_calendar=resolved_cal,
        raw_date_text=raw_expiry.strip(),
        days_until_expiry=days_until,
        renewal_notice_days=notice_days,
        owner_email=owner_email,
        evidence=_chunk_to_evidence(doc, cited_chunk),
        notes=str(rationale).strip() if isinstance(rationale, str) and rationale.strip() else None,
    )
    return record, usage
