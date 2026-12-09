"""Content-based file type detection, macro/archive guards, and filename sanitization."""

import io
import posixpath
import re
import zipfile
from dataclasses import dataclass
from enum import StrEnum

from fastapi import status

from app.core.exceptions import AppError
from app.storage.base import compute_sha256


class DocumentType(StrEnum):
    """Supported enterprise document types."""

    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"
    TXT = "txt"


DOCUMENT_MIME_TYPES: dict[DocumentType, str] = {
    DocumentType.PDF: "application/pdf",
    DocumentType.DOCX: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    DocumentType.XLSX: (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    ),
    DocumentType.CSV: "text/csv",
    DocumentType.TXT: "text/plain",
}

_EXTENSION_MAP: dict[str, DocumentType] = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".xlsx": DocumentType.XLSX,
    ".csv": DocumentType.CSV,
    ".txt": DocumentType.TXT,
}

_FORBIDDEN_EXECUTABLE_PREFIXES: tuple[bytes, ...] = (
    b"MZ",
    b"\x7fELF",
    b"\xca\xfe\xba\xbe",
    b"\xcf\xfa\xed\xfe",
    b"#!",
)

_MAX_ARCHIVE_ENTRIES = 5000
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*]+')
_MULTISPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    """Result of validating an uploaded document payload."""

    filename: str
    document_type: DocumentType
    content_type: str
    size_bytes: int
    content_sha256: str


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip path components and unsafe characters while preserving Unicode names."""
    if not raw_filename:
        return "unnamed_document"

    normalized = raw_filename.replace("\\", "/")
    basename = posixpath.basename(normalized).strip()
    basename = _CONTROL_CHARS_RE.sub("", basename)
    basename = _UNSAFE_FILENAME_CHARS_RE.sub("_", basename)
    basename = _MULTISPACE_RE.sub(" ", basename).strip(" .")

    if not basename:
        return "unnamed_document"
    if len(basename) <= 200:
        return basename

    stem, ext = posixpath.splitext(basename)
    keep_len = max(1, 200 - len(ext))
    return f"{stem[:keep_len]}{ext}"


def _inspect_ooxml_zip(data: bytes) -> DocumentType:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_ARCHIVE_ENTRIES:
                raise AppError(
                    "Archive contains too many entries.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="unsafe_archive",
                )

            total_uncompressed = 0
            entry_names: set[str] = set()
            for info in infos:
                lower_name = info.filename.lower()
                if ".." in info.filename.split("/") or info.filename.startswith("/"):
                    raise AppError(
                        "Archive contains unsafe member paths.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="unsafe_archive",
                    )
                if "vbaproject.bin" in lower_name:
                    raise AppError(
                        "Macro-enabled Office documents are not permitted.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="macro_not_allowed",
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise AppError(
                        "Archive uncompressed size exceeds safety limits.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="unsafe_archive",
                    )
                entry_names.add(info.filename)
    except AppError:
        raise
    except zipfile.BadZipFile as exc:
        raise AppError(
            "Corrupted Office archive file.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_file",
        ) from exc

    if "word/document.xml" in entry_names:
        return DocumentType.DOCX
    if "xl/workbook.xml" in entry_names:
        return DocumentType.XLSX

    raise AppError(
        "Unsupported archive format. Only PDF, DOCX, XLSX, CSV, and TXT files are allowed.",
        status_code=status.HTTP_400_BAD_REQUEST,
        error_code="unsupported_file_type",
    )


def detect_document_type(filename: str, data: bytes) -> DocumentType:
    """Determine document type strictly from binary/text content and validate extension."""
    for prefix in _FORBIDDEN_EXECUTABLE_PREFIXES:
        if data.startswith(prefix):
            raise AppError(
                "Executable or script files are not permitted.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="unsupported_file_type",
            )

    ext = posixpath.splitext(filename)[1].lower()
    expected_from_ext = _EXTENSION_MAP.get(ext)

    detected: DocumentType | None = None
    if data.startswith(b"%PDF-"):
        detected = DocumentType.PDF
    elif data.startswith(b"PK\x03\x04"):
        detected = _inspect_ooxml_zip(data)
    elif b"\x00" not in data:
        try:
            decoded = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise AppError(
                "Unsupported binary file format.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="unsupported_file_type",
            ) from exc

        if not decoded.strip():
            raise AppError(
                "Uploaded text file contains no readable content.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="empty_file",
            )
        detected = DocumentType.CSV if ext == ".csv" else DocumentType.TXT
    else:
        raise AppError(
            "Unsupported binary file format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="unsupported_file_type",
        )

    if expected_from_ext is not None and expected_from_ext != detected:
        raise AppError(
            f"File extension '{ext}' does not match detected content type '{detected.value}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="file_type_mismatch",
        )

    if ext and expected_from_ext is None:
        raise AppError(
            f"Unsupported file extension '{ext}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="unsupported_file_type",
        )

    return detected


def validate_and_detect_upload(
    *,
    raw_filename: str | None,
    data: bytes,
    max_size_bytes: int,
) -> ValidatedUpload:
    """Validate upload size, non-empty payload, filename safety, and content type."""
    size_bytes = len(data)
    if size_bytes == 0:
        raise AppError(
            "Uploaded file is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="empty_file",
        )
    if size_bytes > max_size_bytes:
        raise AppError(
            f"File size exceeds maximum limit of {max_size_bytes} bytes.",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            error_code="file_too_large",
        )

    safe_name = sanitize_filename(raw_filename)
    doc_type = detect_document_type(safe_name, data)
    return ValidatedUpload(
        filename=safe_name,
        document_type=doc_type,
        content_type=DOCUMENT_MIME_TYPES[doc_type],
        size_bytes=size_bytes,
        content_sha256=compute_sha256(data),
    )
