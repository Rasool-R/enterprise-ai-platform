"""Unit tests for normalization, multi-format extraction, selective OCR, and chunking."""

import io

import docx
import openpyxl
import pymupdf
import pytest
from app.core.exceptions import AppError
from app.ingestion.chunker import StructurePreservingChunker
from app.ingestion.extractors import (
    CsvExtractor,
    DocxExtractor,
    ExtractorRegistry,
    PdfExtractor,
    TxtExtractor,
    XlsxExtractor,
    default_extractor_registry,
)
from app.ingestion.normalizer import detect_language, normalize_text
from app.ingestion.validation import DocumentType


class _FakeOcrEngine:
    def __init__(self, *, available: bool = True, text: str = "Scanned OCR Clause") -> None:
        self._available = available
        self._text = text
        self.calls = 0

    @property
    def languages(self) -> str:
        return "eng+fas"

    def is_available(self) -> bool:
        return self._available

    def extract_text(self, image_bytes: bytes) -> str:
        assert image_bytes.startswith(b"\x89PNG")
        self.calls += 1
        return self._text


def _build_pdf_bytes(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        return bytes(pdf.tobytes())
    finally:
        pdf.close()


def _build_docx_bytes() -> bytes:
    doc = docx.Document()
    doc.core_properties.title = "Vendor Policy"
    doc.add_heading("Section 1: Overview", level=1)
    doc.add_paragraph("Annual leave is 20 days for full-time staff.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Vendor"
    table.rows[0].cells[1].text = "Expiry"
    table.rows[1].cells[0].text = "Alpha Cloud"
    table.rows[1].cells[1].text = "2027-01-15"
    doc.add_heading("ماده ۲: پشتیبانی", level=2)
    doc.add_paragraph("پشتیبانی در ساعات اداری ارائه می‌شود.")

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Contracts"
    ws1.append(["Vendor", "Expiry Date", "Owner"])
    ws1.append(["Alpha Cloud", "2027-01-15", "ops@acme.example"])
    ws1.append(["Beta Data", "2027-03-01", "legal@acme.example"])

    ws2 = wb.create_sheet(title="گزارش")
    ws2.append(["عنوان", "مبلغ"])
    ws2.append(["پشتیبانی سالانه", 45000])

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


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
    assert extracted.metadata["ocr_status"] == "pending"


def test_pdf_extractor_runs_ocr_only_on_empty_pages_and_reports_unavailability() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Native text page.",
            "",
            "Another native text page.",
        ]
    )
    ocr = _FakeOcrEngine(available=True, text="بند اسکن‌شده قرارداد")
    extracted = PdfExtractor(ocr_engine=ocr, ocr_dpi=150).extract(pdf_bytes)

    assert ocr.calls == 1
    assert extracted.pages[0].ocr_applied is False
    assert extracted.pages[1].ocr_applied is True
    assert extracted.pages[1].needs_ocr is False
    assert "بند اسکن‌شده" in extracted.pages[1].text
    assert extracted.metadata["ocr_applied_pages"] == [2]
    assert extracted.metadata["ocr_status"] == "applied"
    assert extracted.metadata["needs_ocr"] is False

    missing_ocr = _FakeOcrEngine(available=False)
    fallback = PdfExtractor(ocr_engine=missing_ocr).extract(pdf_bytes)
    assert missing_ocr.calls == 0
    assert fallback.metadata["ocr_status"] == "unavailable"
    assert fallback.metadata["needs_ocr"] is True


def test_pdf_extractor_rejects_corrupted_bytes() -> None:
    with pytest.raises(AppError) as exc_info:
        PdfExtractor().extract(b"%PDF-1.4 corrupted-binary-stream")
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == "extraction_failed"


def test_docx_extractor_preserves_headings_tables_and_bilingual_text() -> None:
    extracted = DocxExtractor().extract(_build_docx_bytes())

    assert extracted.document_type == DocumentType.DOCX
    assert extracted.page_count == 1
    assert extracted.metadata["title"] == "Vendor Policy"
    assert extracted.metadata["table_count"] == 1
    assert extracted.metadata["paragraph_count"] >= 4
    text = extracted.pages[0].text
    assert "# Section 1: Overview" in text
    assert "Vendor: Alpha Cloud | Expiry: 2027-01-15" in text
    assert "## ماده ۲: پشتیبانی" in text

    chunks = StructurePreservingChunker(max_chars=240, overlap_chars=30).chunk_document(extracted)
    assert any(c.section_title == "Section 1: Overview" for c in chunks)
    assert any(c.section_title and "ماده 2" in c.section_title for c in chunks)

    with pytest.raises(AppError) as bad_exc:
        DocxExtractor().extract(b"not-a-valid-docx")
    assert bad_exc.value.status_code == 422


def test_xlsx_extractor_creates_logical_pages_per_sheet() -> None:
    extracted = XlsxExtractor().extract(_build_xlsx_bytes())

    assert extracted.document_type == DocumentType.XLSX
    assert extracted.page_count == 2
    assert extracted.metadata["sheet_names"] == ["Contracts", "گزارش"]
    assert extracted.metadata["total_rows"] == 5
    assert "# Sheet: Contracts" in extracted.pages[0].text
    assert "Vendor: Alpha Cloud | Expiry Date: 2027-01-15 | Owner: ops@acme.example" in (
        extracted.pages[0].text
    )
    assert "# Sheet: گزارش" in extracted.pages[1].text
    assert "45000" in extracted.pages[1].text

    chunks = StructurePreservingChunker(max_chars=300, overlap_chars=30).chunk_document(extracted)
    assert {c.page_number for c in chunks} == {1, 2}
    assert any(c.section_title == "Sheet: Contracts" for c in chunks)

    with pytest.raises(AppError) as bad_exc:
        XlsxExtractor().extract(b"corrupted-xlsx")
    assert bad_exc.value.status_code == 422


def test_csv_extractor_handles_delimiters_utf8_and_persian_cp1256() -> None:
    csv_utf8 = "vendor;expiry_date;status\nAlpha Cloud;2027-01-15;active\n".encode("utf-8-sig")
    extracted = CsvExtractor().extract(csv_utf8)

    assert extracted.document_type == DocumentType.CSV
    assert extracted.metadata["delimiter"] == ";"
    assert extracted.metadata["row_count"] == 2
    assert "vendor: Alpha Cloud | expiry_date: 2027-01-15 | status: active" in (
        extracted.pages[0].text
    )

    csv_cp1256 = "نام,مقدار\nقرارداد فارسي,100\n".encode("cp1256")
    legacy = CsvExtractor().extract(csv_cp1256)
    assert legacy.metadata["encoding"] == "cp1256"
    assert "قرارداد" in normalize_text(legacy.pages[0].text)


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


def test_extractor_registry_supports_all_formats_and_rejects_unregistered() -> None:
    registry = default_extractor_registry()
    for doc_type in DocumentType:
        assert registry.supports(doc_type) is True

    limited = ExtractorRegistry({DocumentType.TXT: TxtExtractor()})
    with pytest.raises(AppError) as exc_info:
        limited.extract(DocumentType.XLSX, b"dummy")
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

    body_chunks = [c for c in chunks if "Sentence number" in c.content]
    assert len(body_chunks) >= 2
    assert body_chunks[1].char_start < body_chunks[0].char_end
