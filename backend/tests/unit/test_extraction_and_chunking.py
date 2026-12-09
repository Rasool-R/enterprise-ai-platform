"""Unit tests for Persian/English normalization, PDF/TXT extraction, and chunking."""

import pymupdf
import pytest

from app.core.exceptions import AppError
from app.ingestion.chunker import StructurePreservingChunker
from app.ingestion.extractors import (
    PdfExtractor,
    TxtExtractor,
    default_extractor_registry,
)
from app.ingestion.normalizer import detect_language, normalize_text
from app.ingestion.validation import DocumentType


def _build_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return bytes(doc.tobytes())
    finally:
        doc.close()


def test_normalize_text_handles_persian_variants_zwnj_and_digits() -> None:
    raw = "كـتاب\u200f هاي   می \u200c خواهد \u064aك قرارداد در سال ۱۴۰۵ و ٢٠٢٦\r\n\r\n\r\nآزمون"
    normalized = normalize_text(raw)

    assert "کتاب" in normalized
    assert "می\u200cخواهد" in normalized
    assert "یک" in normalized
    assert "1405" in normalized
    assert "2026" in normalized
    assert "آزمون" in normalized
    assert "\u0640" not in normalized
    assert "\u200f" not in normalized
    assert "\n\n\n" not in normalized


def test_detect_language_classifies_fa_en_and_mixed() -> None:
    assert detect_language("قرارداد اجاره دفتر مرکزی شرکت") == "fa"
    assert detect_language("Annual leave policy for full-time employees.") == "en"
    assert detect_language("قرارداد API و سرویس FastAPI برای سازمان") == "mixed"
    assert detect_language("123456 --- 999") == "unknown"


def test_pdf_extractor_extracts_pages_and_flags_empty_pages_for_ocr() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Section 1: Overview\n\nThis agreement expires on 2027-01-15.",
            "",
            "Section 2: Renewal\n\nNotice must be provided 30 days in advance.",
        ]
    )
    extracted = PdfExtractor().extract(pdf_bytes)

    assert extracted.document_type == DocumentType.PDF
    assert extracted.page_count == 3
    assert "2027-01-15" in extracted.pages[0].text
    assert extracted.pages[0].needs_ocr is False
    assert extracted.pages[1].needs_ocr is True
    assert extracted.pages[2].needs_ocr is False
    assert extracted.metadata["empty_page_numbers"] == [2]
    assert extracted.metadata["needs_ocr"] is True


def test_pdf_extractor_rejects_corrupted_bytes() -> None:
    with pytest.raises(AppError) as exc_info:
        PdfExtractor().extract(b"%PDF-1.4 corrupted-binary-stream")
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == "extraction_failed"


def test_txt_extractor_handles_utf8_formfeed_and_cp1256() -> None:
    utf8_bytes = "ماده ۱: تعاریف\nمتن صفحه اول\fماده ۲: مدت قرارداد\nمتن صفحه دوم".encode()
    extracted = TxtExtractor().extract(utf8_bytes)

    assert extracted.document_type == DocumentType.TXT
    assert extracted.page_count == 2
    assert extracted.metadata["encoding"] == "utf-8-sig"
    assert "صفحه اول" in extracted.pages[0].text
    assert "صفحه دوم" in extracted.pages[1].text

    cp1256_bytes = "قرارداد فارسي با كدگذاري ويندوز".encode("cp1256")
    legacy = TxtExtractor().extract(cp1256_bytes)
    assert legacy.metadata["encoding"] == "cp1256"
    assert "قرارداد" in legacy.pages[0].text
    assert "فارسی" in normalize_text(legacy.pages[0].text)


def test_extractor_registry_dispatches_and_rejects_unregistered_types() -> None:
    registry = default_extractor_registry()
    assert registry.supports(DocumentType.PDF) is True
    assert registry.supports(DocumentType.TXT) is True

    with pytest.raises(AppError) as exc_info:
        registry.extract(DocumentType.XLSX, b"dummy")
    assert exc_info.value.error_code == "extractor_not_available"


def test_chunker_preserves_structure_citations_and_offsets_for_english_and_persian() -> None:
    persian_doc_text = (
        "ماده ۱: موضوع قرارداد\n\n"
        "این قرارداد جهت ارائه خدمات پشتیبانی نرم\u200cافزاری منعقد می\u200cگردد. "
        "پیمانکار متعهد به پاسخگویی در ساعات اداری است.\n\n"
        "ماده ۲: مدت و انقضا\n\n"
        "مدت این قرارداد از تاریخ ۱۴۰۵/۰۱/۰۱ به مدت دوازده ماه است و در تاریخ ۱۴۰۵/۱۲/۲۹ "
        "منقضی می\u200cشود. تمدید آن منوط به توافق کتبی طرفین است."
    )
    extracted = TxtExtractor().extract(persian_doc_text.encode("utf-8"))
    chunker = StructurePreservingChunker(max_chars=180, overlap_chars=30)
    chunks = chunker.chunk_document(extracted)

    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    normalized_page = normalize_text(extracted.pages[0].text)
    for chunk in chunks:
        assert chunk.page_number == 1
        assert chunk.language == "fa"
        assert chunk.token_estimate >= 1
        assert normalized_page[chunk.char_start : chunk.char_end] == chunk.content

    sections = [c.section_title for c in chunks]
    assert any(s and "ماده 1" in s for s in sections)
    assert any(s and "ماده 2" in s for s in sections)


def test_chunker_splits_oversized_paragraph_with_overlap() -> None:
    long_para = " ".join(f"Sentence number {i} contains policy details." for i in range(1, 25))
    extracted = TxtExtractor().extract(f"# HR Policy\n\n{long_para}".encode())

    chunker = StructurePreservingChunker(max_chars=220, overlap_chars=40)
    chunks = chunker.chunk_document(extracted)

    assert len(chunks) >= 4
    normalized_page = normalize_text(extracted.pages[0].text)
    for chunk in chunks:
        assert len(chunk.content) <= 220
        assert chunk.section_title == "HR Policy"
        assert chunk.language == "en"
        assert normalized_page[chunk.char_start : chunk.char_end] == chunk.content

    # Consecutive oversized segments carry overlapping character spans.
    body_chunks = [c for c in chunks if "Sentence number" in c.content]
    assert len(body_chunks) >= 2
    assert body_chunks[1].char_start < body_chunks[0].char_end
