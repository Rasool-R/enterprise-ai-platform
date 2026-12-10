"""Text extractors for PDF, DOCX, XLSX, CSV, and TXT behind a pluggable registry."""

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import docx
import openpyxl
import pymupdf
import structlog
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.ingestion.ocr import OcrEngine, TesseractOcrEngine
from app.ingestion.validation import DocumentType

logger = structlog.get_logger("app.ingestion.extractors")

_HEADING_STYLE_RE = re.compile(r"^Heading\s+(\d)$", re.IGNORECASE)
_MAX_SPREADSHEET_ROWS_PER_SHEET = 5000
_MAX_SPREADSHEET_CELLS = 50_000
_CSV_ROWS_PER_BLOCK = 25


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Extracted text and provenance metadata for one logical page or worksheet."""

    page_number: int
    text: str
    needs_ocr: bool = False
    ocr_applied: bool = False


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Normalized extraction output across all pages of a document."""

    document_type: DocumentType
    pages: tuple[ExtractedPage, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)


class TextExtractor(Protocol):
    """Interface implemented by format-specific document extractors."""

    def extract(self, data: bytes) -> ExtractedDocument:
        """Extract structured page-level text from raw file bytes."""
        ...


def _decode_text_bytes(data: bytes) -> tuple[str, str]:
    """Decode UTF-8 (with optional BOM) or legacy Persian cp1256 bytes."""
    for encoding in ("utf-8-sig", "cp1256"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AppError(
        "Unable to decode plain-text document.",
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        error_code="extraction_failed",
    )


def _format_tabular_row(headers: list[str], cells: list[str]) -> str:
    """Format a spreadsheet or CSV row with column headers when available."""
    if headers and len(headers) >= len(cells):
        pairs = [
            f"{headers[idx]}: {value}" if headers[idx] else value
            for idx, value in enumerate(cells)
            if value
        ]
        if pairs:
            return " | ".join(pairs)
    return " | ".join(value for value in cells if value)


class PdfExtractor:
    """Fast CPU-only PDF text extractor powered by PyMuPDF with selective OCR fallback."""

    def __init__(
        self,
        *,
        ocr_engine: OcrEngine | None = None,
        ocr_dpi: int = 200,
    ) -> None:
        self._ocr_engine = ocr_engine
        self._ocr_dpi = ocr_dpi

    def extract(self, data: bytes) -> ExtractedDocument:
        try:
            pdf = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise AppError(
                "Unable to open PDF document for text extraction.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="extraction_failed",
            ) from exc

        try:
            if getattr(pdf, "needs_pass", False):
                raise AppError(
                    "Password-protected PDF documents are not supported.",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    error_code="encrypted_document",
                )

            pages: list[ExtractedPage] = []
            empty_pages: list[int] = []
            ocr_applied_pages: list[int] = []
            ocr_unavailable = False

            for idx, page in enumerate(pdf, start=1):
                raw_text = str(page.get_text("text") or "")
                ocr_applied = False
                is_empty = not raw_text.strip()

                if is_empty and self._ocr_engine is not None:
                    if self._ocr_engine.is_available():
                        pix = page.get_pixmap(dpi=self._ocr_dpi)
                        png_bytes = bytes(pix.tobytes("png"))
                        ocr_text = self._ocr_engine.extract_text(png_bytes)
                        if ocr_text.strip():
                            raw_text = ocr_text
                            is_empty = False
                            ocr_applied = True
                            ocr_applied_pages.append(idx)
                    else:
                        ocr_unavailable = True

                if is_empty:
                    empty_pages.append(idx)

                pages.append(
                    ExtractedPage(
                        page_number=idx,
                        text=raw_text,
                        needs_ocr=is_empty,
                        ocr_applied=ocr_applied,
                    )
                )

            if ocr_unavailable:
                logger.warning(
                    "ocr_binary_unavailable",
                    empty_pages=len(empty_pages),
                )

            ocr_status = "not_needed"
            if ocr_applied_pages:
                ocr_status = "applied"
            elif ocr_unavailable and empty_pages:
                ocr_status = "unavailable"
            elif empty_pages:
                ocr_status = "pending"

            raw_meta = pdf.metadata if isinstance(pdf.metadata, dict) else {}
            metadata: dict[str, Any] = {
                "page_count": len(pages),
                "empty_page_numbers": empty_pages,
                "ocr_applied_pages": ocr_applied_pages,
                "ocr_status": ocr_status,
                "needs_ocr": bool(empty_pages),
            }
            for key in ("title", "author", "subject"):
                val = raw_meta.get(key)
                if isinstance(val, str) and val.strip():
                    metadata[key] = val.strip()

            return ExtractedDocument(
                document_type=DocumentType.PDF,
                pages=tuple(pages),
                metadata=metadata,
            )
        finally:
            pdf.close()


class DocxExtractor:
    """Structure-aware Microsoft Word (.docx) extractor preserving headings and tables."""

    def extract(self, data: bytes) -> ExtractedDocument:
        try:
            document = docx.Document(io.BytesIO(data))
        except Exception as exc:
            raise AppError(
                "Unable to open DOCX document for text extraction.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="extraction_failed",
            ) from exc

        blocks: list[str] = []
        paragraph_count = 0
        table_count = 0

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, document)
                text = str(paragraph.text or "").strip()
                if not text:
                    continue
                paragraph_count += 1
                style_name = str(getattr(paragraph.style, "name", "") or "")
                heading_match = _HEADING_STYLE_RE.match(style_name)
                if heading_match is not None:
                    level = min(6, max(1, int(heading_match.group(1))))
                    blocks.append(f"{'#' * level} {text}")
                else:
                    blocks.append(text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                table_lines: list[str] = []
                headers: list[str] = []
                for row_idx, row in enumerate(table.rows):
                    cells = [str(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
                    if not any(cells):
                        continue
                    if row_idx == 0:
                        headers = cells
                        table_lines.append(" | ".join(c for c in cells if c))
                    else:
                        formatted = _format_tabular_row(headers, cells)
                        if formatted:
                            table_lines.append(formatted)
                if table_lines:
                    table_count += 1
                    blocks.append("\n".join(table_lines))

        full_text = "\n\n".join(blocks)
        metadata: dict[str, Any] = {
            "page_count": 1,
            "paragraph_count": paragraph_count,
            "table_count": table_count,
            "needs_ocr": False,
        }
        core_props = getattr(document, "core_properties", None)
        if core_props is not None:
            for attr in ("title", "author", "subject"):
                val = getattr(core_props, attr, None)
                if isinstance(val, str) and val.strip():
                    metadata[attr] = val.strip()

        return ExtractedDocument(
            document_type=DocumentType.DOCX,
            pages=(ExtractedPage(page_number=1, text=full_text, needs_ocr=False),),
            metadata=metadata,
        )


class XlsxExtractor:
    """Read-only Excel (.xlsx) extractor mapping each worksheet to a logical page."""

    def extract(self, data: bytes) -> ExtractedDocument:
        try:
            workbook = openpyxl.load_workbook(
                io.BytesIO(data),
                read_only=True,
                data_only=True,
            )
        except Exception as exc:
            raise AppError(
                "Unable to open XLSX workbook for text extraction.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="extraction_failed",
            ) from exc

        try:
            pages: list[ExtractedPage] = []
            sheet_names: list[str] = []
            total_rows = 0
            total_cells = 0
            truncated = False

            for sheet in workbook.worksheets:
                sheet_title = str(sheet.title or f"Sheet{len(pages) + 1}").strip()
                headers: list[str] = []
                row_lines: list[str] = []
                sheet_row_count = 0

                for raw_row in sheet.iter_rows(values_only=True):
                    if sheet_row_count >= _MAX_SPREADSHEET_ROWS_PER_SHEET:
                        truncated = True
                        break
                    cells = ["" if val is None else str(val).strip() for val in raw_row]
                    if not any(cells):
                        continue

                    total_cells += len(cells)
                    if total_cells > _MAX_SPREADSHEET_CELLS:
                        truncated = True
                        break

                    sheet_row_count += 1
                    total_rows += 1
                    if not headers:
                        headers = cells
                        row_lines.append(" | ".join(c for c in cells if c))
                    else:
                        formatted = _format_tabular_row(headers, cells)
                        if formatted:
                            row_lines.append(formatted)

                if not row_lines:
                    continue

                blocks = [f"# Sheet: {sheet_title}"]
                for start in range(0, len(row_lines), _CSV_ROWS_PER_BLOCK):
                    blocks.append("\n".join(row_lines[start : start + _CSV_ROWS_PER_BLOCK]))

                sheet_names.append(sheet_title)
                pages.append(
                    ExtractedPage(
                        page_number=len(pages) + 1,
                        text="\n\n".join(blocks),
                        needs_ocr=False,
                    )
                )

            if not pages:
                pages.append(ExtractedPage(page_number=1, text="", needs_ocr=False))

            return ExtractedDocument(
                document_type=DocumentType.XLSX,
                pages=tuple(pages),
                metadata={
                    "page_count": len(pages),
                    "sheet_names": sheet_names,
                    "total_rows": total_rows,
                    "truncated": truncated,
                    "needs_ocr": False,
                },
            )
        finally:
            workbook.close()


class CsvExtractor:
    """Delimiter-aware CSV extractor supporting UTF-8 and Persian cp1256 encodings."""

    def extract(self, data: bytes) -> ExtractedDocument:
        decoded, encoding_used = _decode_text_bytes(data)
        sample = decoded[:4096]
        delimiter = ","
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = ","

        reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
        headers: list[str] = []
        row_lines: list[str] = []
        row_count = 0

        for raw_row in reader:
            if row_count >= _MAX_SPREADSHEET_ROWS_PER_SHEET:
                break
            cells = [cell.strip() for cell in raw_row]
            if not any(cells):
                continue
            row_count += 1
            if not headers:
                headers = cells
                row_lines.append(" | ".join(c for c in cells if c))
            else:
                formatted = _format_tabular_row(headers, cells)
                if formatted:
                    row_lines.append(formatted)

        blocks: list[str] = []
        for start in range(0, len(row_lines), _CSV_ROWS_PER_BLOCK):
            blocks.append("\n".join(row_lines[start : start + _CSV_ROWS_PER_BLOCK]))

        return ExtractedDocument(
            document_type=DocumentType.CSV,
            pages=(ExtractedPage(page_number=1, text="\n\n".join(blocks), needs_ocr=False),),
            metadata={
                "page_count": 1,
                "encoding": encoding_used,
                "delimiter": delimiter,
                "columns": headers,
                "row_count": row_count,
                "needs_ocr": False,
            },
        )


class TxtExtractor:
    """Plain-text extractor supporting UTF-8 and legacy Persian cp1256 fallback."""

    def extract(self, data: bytes) -> ExtractedDocument:
        decoded, encoding_used = _decode_text_bytes(data)
        raw_pages = decoded.split("\f") if "\f" in decoded else [decoded]
        pages = tuple(
            ExtractedPage(
                page_number=idx,
                text=page_text,
                needs_ocr=False,
            )
            for idx, page_text in enumerate(raw_pages, start=1)
        )
        return ExtractedDocument(
            document_type=DocumentType.TXT,
            pages=pages,
            metadata={
                "page_count": len(pages),
                "encoding": encoding_used,
                "line_count": len(decoded.splitlines()),
                "needs_ocr": False,
            },
        )


class ExtractorRegistry:
    """Dispatch table mapping DocumentType values to registered extractors."""

    def __init__(self, extractors: dict[DocumentType, TextExtractor]) -> None:
        self._extractors = dict(extractors)

    def supports(self, document_type: DocumentType) -> bool:
        """Return True if an extractor is registered for the document type."""
        return document_type in self._extractors

    def extract(self, document_type: DocumentType, data: bytes) -> ExtractedDocument:
        """Extract page-level text using the registered extractor."""
        extractor = self._extractors.get(document_type)
        if extractor is None:
            raise AppError(
                f"No text extractor is registered for document type '{document_type.value}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="extractor_not_available",
            )
        return extractor.extract(data)


def default_extractor_registry(
    *,
    ocr_engine: OcrEngine | None = None,
    ocr_dpi: int = 200,
) -> ExtractorRegistry:
    """Return the default extractor registry covering PDF, DOCX, XLSX, CSV, and TXT."""
    return ExtractorRegistry(
        {
            DocumentType.PDF: PdfExtractor(ocr_engine=ocr_engine, ocr_dpi=ocr_dpi),
            DocumentType.DOCX: DocxExtractor(),
            DocumentType.XLSX: XlsxExtractor(),
            DocumentType.CSV: CsvExtractor(),
            DocumentType.TXT: TxtExtractor(),
        }
    )


def build_extractor_registry(settings: Settings) -> ExtractorRegistry:
    """Build the configured ExtractorRegistry including optional Tesseract OCR."""
    ocr_engine: OcrEngine | None = (
        TesseractOcrEngine(languages=settings.ocr_languages) if settings.ocr_enabled else None
    )
    return default_extractor_registry(
        ocr_engine=ocr_engine,
        ocr_dpi=settings.ocr_dpi,
    )
