"""Text extractors for enterprise documents behind a pluggable registry."""

from dataclasses import dataclass, field
from typing import Any, Protocol

import pymupdf
from fastapi import status

from app.core.exceptions import AppError
from app.ingestion.validation import DocumentType


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Extracted text and provenance metadata for one logical page."""

    page_number: int
    text: str
    needs_ocr: bool = False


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


class PdfExtractor:
    """Fast CPU-only PDF text extractor powered by PyMuPDF."""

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
            for idx, page in enumerate(pdf, start=1):
                raw_text = str(page.get_text("text") or "")
                is_empty = not raw_text.strip()
                if is_empty:
                    empty_pages.append(idx)
                pages.append(
                    ExtractedPage(
                        page_number=idx,
                        text=raw_text,
                        needs_ocr=is_empty,
                    )
                )

            raw_meta = pdf.metadata if isinstance(pdf.metadata, dict) else {}
            metadata: dict[str, Any] = {
                "page_count": len(pages),
                "empty_page_numbers": empty_pages,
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


class TxtExtractor:
    """Plain-text extractor supporting UTF-8 and legacy Persian cp1256 fallback."""

    def extract(self, data: bytes) -> ExtractedDocument:
        decoded: str | None = None
        encoding_used = "utf-8-sig"
        for encoding in ("utf-8-sig", "cp1256"):
            try:
                decoded = data.decode(encoding)
                encoding_used = encoding
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            raise AppError(
                "Unable to decode plain-text document.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="extraction_failed",
            )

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


def default_extractor_registry() -> ExtractorRegistry:
    """Return the default extractor registry for supported document formats."""
    return ExtractorRegistry(
        {
            DocumentType.PDF: PdfExtractor(),
            DocumentType.TXT: TxtExtractor(),
        }
    )
