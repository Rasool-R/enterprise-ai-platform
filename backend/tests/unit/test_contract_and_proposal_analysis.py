"""Unit tests for Gregorian/Shamsi date parsing, contract expiry analysis, and proposal comparison."""

import json
import uuid
from datetime import date

from app.analysis.contracts import (
    extract_contract_deterministic,
    extract_contract_with_optional_llm_fallback,
)
from app.analysis.dates import (
    extract_contract_reference,
    extract_dates_from_text,
    extract_owner_email,
    extract_renewal_notice_days,
    gregorian_to_jalali,
    jalali_to_gregorian,
    parse_single_date,
    validate_and_convert_jalali,
)
from app.analysis.proposals import evaluate_proposal_criterion
from app.ingestion.models import Document, DocumentChunk
from app.rag.retriever import RetrievedChunk

from tests.conftest import FakeLLMProvider


def _make_doc(filename: str) -> Document:
    return Document(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        filename=filename,
        content_type="text/plain",
        document_type="txt",
        size_bytes=120,
        content_sha256="a" * 64,
        storage_key=f"org/{uuid.uuid4()}/original.txt",
        status="ready",
        current_stage="completed",
    )


def _make_chunk(doc: Document, content: str, *, page: int = 1, idx: int = 0) -> DocumentChunk:
    return DocumentChunk(
        id=uuid.uuid4(),
        organization_id=doc.organization_id,
        document_id=doc.id,
        chunk_index=idx,
        content=content,
        page_number=page,
        section_title="Term",
        char_start=0,
        char_end=len(content),
        token_estimate=20,
        language="en",
    )


def test_jalali_and_gregorian_calendar_roundtrip_and_leap_year_validation() -> None:
    assert jalali_to_gregorian(1404, 1, 1) == date(2025, 3, 21)
    assert jalali_to_gregorian(1403, 12, 30) == date(2025, 3, 20)
    assert jalali_to_gregorian(1405, 12, 29) == date(2027, 3, 20)

    assert gregorian_to_jalali(2025, 3, 21) == (1404, 1, 1)
    assert gregorian_to_jalali(2025, 3, 20) == (1403, 12, 30)
    assert gregorian_to_jalali(2027, 3, 20) == (1405, 12, 29)

    # 1403 is a leap year (Esfand 30 valid); 1405 is not a leap year (Esfand 30 rejected).
    assert validate_and_convert_jalali(1403, 12, 30) == date(2025, 3, 20)
    assert validate_and_convert_jalali(1405, 12, 30) is None
    assert validate_and_convert_jalali(1405, 7, 31) is None


def test_parse_single_date_and_extract_bilingual_dates_with_context_scoring() -> None:
    assert parse_single_date("2027-01-15") == (date(2027, 1, 15), "gregorian", "1405/10/25")
    assert parse_single_date("January 15, 2027") == (date(2027, 1, 15), "gregorian", "1405/10/25")
    assert parse_single_date("15 Jan 2027") == (date(2027, 1, 15), "gregorian", "1405/10/25")
    assert parse_single_date("۱۴۰۵/۱۲/۲۹") == (date(2027, 3, 20), "shamsi", "1405/12/29")
    assert parse_single_date("۲۹ اسفند ۱۴۰۵") == (date(2027, 3, 20), "shamsi", "1405/12/29")
    assert parse_single_date("2027-02-30") is None

    text = (
        "Contract CNT-9042-IR effective from 2026-01-15 and expires on 2027-01-15. "
        "Submit 30 days advance renewal notice to procurement@acme.example."
    )
    matches = extract_dates_from_text(text)
    assert len(matches) == 2
    by_date = {m.gregorian_date: m for m in matches}
    assert by_date[date(2027, 1, 15)].expiry_score > by_date[date(2026, 1, 15)].expiry_score
    assert extract_renewal_notice_days(text) == 30
    assert extract_owner_email(text) == "procurement@acme.example"
    assert extract_contract_reference(text) == "CNT-9042-IR"


def test_deterministic_contract_extractor_handles_persian_and_english_windows() -> None:
    en_doc = _make_doc("alpha_cloud.txt")
    en_chunk = _make_chunk(
        en_doc,
        "Contract CNT-101 expires on 2027-01-15. Provide 45-day written renewal notice to ops@acme.example.",
    )
    en_rec = extract_contract_deterministic(
        en_doc,
        [en_chunk],
        reference_date=date(2026, 12, 11),
        window_days=60,
    )
    assert en_rec.status == "expiring_within_window"
    assert en_rec.extraction_method == "deterministic"
    assert en_rec.expiry_date_gregorian == date(2027, 1, 15)
    assert en_rec.days_until_expiry == 35
    assert en_rec.renewal_notice_days == 45
    assert en_rec.owner_email == "ops@acme.example"
    assert en_rec.contract_reference == "CNT-101"
    assert en_rec.evidence is not None

    fa_doc = _make_doc("pars_contract_fa.txt")
    fa_chunk = _make_chunk(
        fa_doc,
        "قرارداد پشتیبانی کد PRS-405 از تاریخ ۱۴۰۴/۱۲/۲۹ آغاز و در تاریخ ۲۹ اسفند ۱۴۰۵ منقضی می‌شود. "
        "تمدید حداقل ۳۰ روز پیش از انقضا اطلاع داده شود.",
    )
    fa_rec = extract_contract_deterministic(
        fa_doc,
        [fa_chunk],
        reference_date=date(2026, 12, 11),
        window_days=100,
    )
    assert fa_rec.status == "expiring_within_window"
    assert fa_rec.source_calendar == "shamsi"
    assert fa_rec.expiry_date_shamsi == "1405/12/29"
    assert fa_rec.expiry_date_gregorian == date(2027, 3, 20)
    assert fa_rec.days_until_expiry == 99
    assert fa_rec.renewal_notice_days == 30
    assert fa_rec.contract_reference == "PRS-405"


async def test_llm_fallback_validates_source_grounding_and_rejects_fabricated_dates() -> None:
    doc = _make_doc("unstructured_agreement.txt")
    # Date present without standard expiry keywords nearby, so deterministic pass yields undetermined.
    chunk = _make_chunk(
        doc,
        "Agreement schedule note: coverage window closes after the final billing milestone 2027-02-20.",
    )

    valid_llm = FakeLLMProvider(
        response_text=json.dumps(
            {
                "found": True,
                "expiry_date": "2027-02-20",
                "calendar": "gregorian",
                "source_id": 1,
                "renewal_notice_days": 30,
                "owner_email": "legal@acme.example",
                "rationale": "Coverage closes on 2027-02-20.",
            }
        )
    )
    record, usage = await extract_contract_with_optional_llm_fallback(
        doc,
        [chunk],
        reference_date=date(2026, 12, 11),
        window_days=90,
        llm_provider=valid_llm,
        use_llm_fallback=True,
        explicitly_selected=True,
    )
    assert record.extraction_method == "llm_validated"
    assert record.status == "expiring_within_window"
    assert record.expiry_date_gregorian == date(2027, 2, 20)
    assert record.owner_email == "legal@acme.example"
    assert usage.total_tokens > 0
    assert usage.prompt_id == "contract_expiry_extract"

    # Fabricated date not present in source chunk must be rejected.
    hallucinating_llm = FakeLLMProvider(
        response_text=json.dumps(
            {
                "found": True,
                "expiry_date": "2028-09-09",
                "calendar": "gregorian",
                "source_id": 1,
                "renewal_notice_days": None,
                "owner_email": None,
                "rationale": "Invented date.",
            }
        )
    )
    rejected, _ = await extract_contract_with_optional_llm_fallback(
        doc,
        [chunk],
        reference_date=date(2026, 12, 11),
        window_days=90,
        llm_provider=hallucinating_llm,
        use_llm_fallback=True,
        explicitly_selected=True,
    )
    assert rejected.status == "undetermined"
    assert rejected.expiry_date_gregorian is None
    assert rejected.notes is not None
    assert "failed source-grounding verification" in rejected.notes


async def test_proposal_criterion_evaluator_enforces_citations_and_refusal() -> None:
    doc = _make_doc("vendor_alpha_proposal.txt")
    retrieved = RetrievedChunk(
        document_id=doc.id,
        filename=doc.filename,
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        content="Managed cloud hosting is priced at 45000 USD annually with 99.9% uptime SLA.",
        page_number=2,
        section_title="Pricing & SLA",
        char_start=0,
        char_end=77,
        score=0.92,
    )

    grounded_llm = FakeLLMProvider(
        response_text=json.dumps(
            {
                "assessment": "Annual managed hosting fee is 45,000 USD [1].",
                "key_value": "45,000 USD/year",
                "insufficient_evidence": False,
            }
        )
    )
    cell, usage = await evaluate_proposal_criterion(
        document=doc,
        criterion="Annual Pricing",
        retrieved_chunks=[retrieved],
        llm_provider=grounded_llm,
    )
    assert cell.grounded is True
    assert cell.insufficient_evidence is False
    assert cell.key_value == "45,000 USD/year"
    assert len(cell.citations) == 1
    assert cell.citations[0].page_number == 2
    assert usage.total_tokens > 0

    # Uncited claim is downgraded to insufficient_evidence automatically.
    uncited_llm = FakeLLMProvider(
        response_text=json.dumps(
            {
                "assessment": "Probably around 45,000 USD without citation.",
                "key_value": "45,000 USD",
                "insufficient_evidence": False,
            }
        )
    )
    downgraded, _ = await evaluate_proposal_criterion(
        document=doc,
        criterion="Annual Pricing",
        retrieved_chunks=[retrieved],
        llm_provider=uncited_llm,
    )
    assert downgraded.grounded is False
    assert downgraded.insufficient_evidence is True
    assert downgraded.citations == []

    # Empty retrieval short-circuits with zero LLM calls.
    empty_llm = FakeLLMProvider()
    empty_cell, empty_usage = await evaluate_proposal_criterion(
        document=doc,
        criterion="امنیت و رمزنگاری داده‌ها",
        retrieved_chunks=[],
        llm_provider=empty_llm,
    )
    assert empty_cell.grounded is False
    assert empty_cell.insufficient_evidence is True
    assert "شواهد کافی" in empty_cell.assessment
    assert empty_usage.total_tokens == 0
    assert empty_llm.calls == []
