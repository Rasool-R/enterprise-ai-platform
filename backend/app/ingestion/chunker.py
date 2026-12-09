"""Structure-preserving chunker with exact page, section, and character citation offsets."""

import re
from dataclasses import dataclass

from app.ingestion.extractors import ExtractedDocument
from app.ingestion.normalizer import DetectedLanguage, detect_language, normalize_text

_HEADING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^#{1,6}\s+\S"),
    re.compile(r"^(?:Section|Article|Clause|Chapter|Part)\s+\d+[\w.-]*\b", re.IGNORECASE),
    re.compile(r"^(?:ماده|بند|فصل|بخش|تبصره)\s+\d+"),
    re.compile(r"^\d+(?:\.\d+){0,2}[.)]?\s+\S"),
)
_SENTENCE_BREAK_CHARS: frozenset[str] = frozenset({".", "!", "?", "؟", "؛", "\n"})


@dataclass(frozen=True, slots=True)
class DocumentChunkData:
    """Self-contained chunk payload carrying verifiable citation coordinates."""

    chunk_index: int
    content: str
    page_number: int
    section_title: str | None
    char_start: int
    char_end: int
    token_estimate: int
    language: DetectedLanguage


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _is_heading(paragraph: str) -> bool:
    if "\n" in paragraph or len(paragraph) > 120:
        return False
    stripped = paragraph.strip()
    if not stripped:
        return False
    return any(pattern.match(stripped) for pattern in _HEADING_PATTERNS)


def _clean_heading_title(heading: str) -> str:
    return heading.lstrip("#").strip()


def _split_paragraphs_with_offsets(text: str) -> list[tuple[int, int, str]]:
    parts = re.split(r"(\n{2,})", text)
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for idx, part in enumerate(parts):
        length = len(part)
        if idx % 2 == 0 and part.strip():
            leading = len(part) - len(part.lstrip())
            trailing = len(part) - len(part.rstrip())
            start = cursor + leading
            end = cursor + length - trailing
            spans.append((start, end, text[start:end]))
        cursor += length
    return spans


def _find_overlap_start(text: str, start: int, end: int, overlap_chars: int) -> int:
    if overlap_chars <= 0 or (end - start) <= overlap_chars:
        return end

    raw_start = end - overlap_chars
    # Snap forward to a word boundary when whitespace exists inside the overlap window.
    for idx in range(raw_start, end):
        if text[idx].isspace():
            next_idx = idx + 1
            while next_idx < end and text[next_idx].isspace():
                next_idx += 1
            if next_idx < end:
                return next_idx
            break
    return raw_start


def _choose_split_point(text: str, start: int, max_end: int, min_end: int) -> int:
    for idx in range(max_end, min_end, -1):
        if text[idx - 1] in _SENTENCE_BREAK_CHARS:
            return idx

    for idx in range(max_end, min_end, -1):
        if text[idx - 1].isspace():
            return idx

    return max_end


def _split_oversized_span(
    text: str,
    span_start: int,
    span_end: int,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    cursor = span_start
    while cursor < span_end:
        while cursor < span_end and text[cursor].isspace():
            cursor += 1
        if cursor >= span_end:
            break

        window_end = min(cursor + max_chars, span_end)
        if window_end < span_end:
            min_end = cursor + max(1, max_chars // 2)
            split_end = _choose_split_point(text, cursor, window_end, min_end)
        else:
            split_end = span_end

        seg_start = cursor
        seg_end = split_end
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1

        if seg_end > seg_start:
            segments.append((seg_start, seg_end))

        if split_end >= span_end:
            break

        next_cursor = (
            _find_overlap_start(text, cursor, split_end, overlap_chars)
            if overlap_chars > 0
            else split_end
        )
        if next_cursor <= cursor:
            next_cursor = split_end
        cursor = next_cursor

    return segments


class StructurePreservingChunker:
    """Chunk normalized page text along heading, paragraph, and sentence boundaries."""

    def __init__(
        self,
        *,
        max_chars: int = 1000,
        overlap_chars: int = 150,
    ) -> None:
        if max_chars < 50:
            raise ValueError("max_chars must be at least 50.")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")
        self._max_chars = max_chars
        self._overlap_chars = overlap_chars

    def chunk_document(self, extracted: ExtractedDocument) -> list[DocumentChunkData]:
        """Normalize and chunk every non-empty page of an extracted document."""
        chunks: list[DocumentChunkData] = []
        current_section: str | None = None

        for page in extracted.pages:
            normalized = normalize_text(page.text)
            if not normalized:
                continue

            page_chunks, current_section = self._chunk_page(
                normalized_text=normalized,
                page_number=page.page_number,
                initial_section=current_section,
                start_index=len(chunks),
            )
            chunks.extend(page_chunks)

        return chunks

    def _build_chunk(
        self,
        *,
        index: int,
        text: str,
        char_start: int,
        char_end: int,
        page_number: int,
        section_title: str | None,
    ) -> DocumentChunkData:
        content = text[char_start:char_end]
        return DocumentChunkData(
            chunk_index=index,
            content=content,
            page_number=page_number,
            section_title=section_title,
            char_start=char_start,
            char_end=char_end,
            token_estimate=_estimate_tokens(content),
            language=detect_language(content),
        )

    def _chunk_page(
        self,
        *,
        normalized_text: str,
        page_number: int,
        initial_section: str | None,
        start_index: int,
    ) -> tuple[list[DocumentChunkData], str | None]:
        paragraphs = _split_paragraphs_with_offsets(normalized_text)
        chunks: list[DocumentChunkData] = []
        section_title = initial_section

        buf_start: int | None = None
        buf_end: int | None = None

        def _flush_buffer() -> None:
            nonlocal buf_start, buf_end
            if buf_start is not None and buf_end is not None and buf_end > buf_start:
                chunks.append(
                    self._build_chunk(
                        index=start_index + len(chunks),
                        text=normalized_text,
                        char_start=buf_start,
                        char_end=buf_end,
                        page_number=page_number,
                        section_title=section_title,
                    )
                )
            buf_start = None
            buf_end = None

        for para_start, para_end, para_text in paragraphs:
            if _is_heading(para_text):
                _flush_buffer()
                section_title = _clean_heading_title(para_text)
                buf_start = para_start
                buf_end = para_end
                continue

            para_len = para_end - para_start
            if para_len > self._max_chars:
                _flush_buffer()
                for seg_start, seg_end in _split_oversized_span(
                    normalized_text,
                    para_start,
                    para_end,
                    max_chars=self._max_chars,
                    overlap_chars=self._overlap_chars,
                ):
                    chunks.append(
                        self._build_chunk(
                            index=start_index + len(chunks),
                            text=normalized_text,
                            char_start=seg_start,
                            char_end=seg_end,
                            page_number=page_number,
                            section_title=section_title,
                        )
                    )
                continue

            if buf_start is None or buf_end is None:
                buf_start = para_start
                buf_end = para_end
                continue

            if (para_end - buf_start) <= self._max_chars:
                buf_end = para_end
                continue

            prev_start = buf_start
            prev_end = buf_end
            _flush_buffer()

            overlap_start = _find_overlap_start(
                normalized_text,
                prev_start,
                prev_end,
                self._overlap_chars,
            )
            if overlap_start < prev_end and (para_end - overlap_start) <= self._max_chars:
                buf_start = overlap_start
            else:
                buf_start = para_start
            buf_end = para_end

        _flush_buffer()
        return chunks, section_title
