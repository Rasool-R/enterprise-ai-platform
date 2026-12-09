"""Unit tests for local storage backend, content-based detection, and upload validation."""

import io
import uuid
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import cast

import pytest
from app.api.dependencies import get_tenant_context
from app.auth.roles import OrganizationRole
from app.core.exceptions import AppError
from app.db.session import get_db_session
from app.db.tenant import TenantContext
from app.ingestion.validation import (
    DocumentType,
    sanitize_filename,
    validate_and_detect_upload,
)
from app.storage.base import build_storage_key
from app.storage.local import LocalStorageBackend
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def test_local_storage_roundtrip_and_traversal_guard(tmp_path: Path) -> None:
    storage = LocalStorageBackend(tmp_path / "objects")
    org_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    key = build_storage_key(org_id, doc_id, "pdf")
    payload = b"%PDF-1.7\nhello"

    stored = storage.save(key, payload)
    assert stored.size_bytes == len(payload)
    assert storage.exists(key) is True
    assert storage.read(key) == payload

    assert storage.delete(key) is True
    assert storage.exists(key) is False
    assert storage.delete(key) is False

    with pytest.raises(ValueError):
        storage.save("../escape.txt", b"bad")
    with pytest.raises(ValueError):
        storage.read("/etc/passwd")


def test_sanitize_filename_strips_paths_and_preserves_persian() -> None:
    assert sanitize_filename("../../secret/قرارداد ۱۴۰۰.pdf") == "قرارداد ۱۴۰۰.pdf"
    assert sanitize_filename("C:\\Users\\admin\\policy\x00.txt") == "policy.txt"
    assert sanitize_filename("   ") == "unnamed_document"


def test_validate_detects_pdf_txt_csv_docx_xlsx() -> None:
    pdf = validate_and_detect_upload(
        raw_filename="policy.pdf",
        data=b"%PDF-1.4\n%sample",
        max_size_bytes=1024,
    )
    assert pdf.document_type == DocumentType.PDF
    assert pdf.content_type == "application/pdf"

    txt = validate_and_detect_upload(
        raw_filename="راهنما.txt",
        data="سیاست مرخصی سالانه سازمان".encode(),
        max_size_bytes=1024,
    )
    assert txt.document_type == DocumentType.TXT

    csv_doc = validate_and_detect_upload(
        raw_filename="contracts.csv",
        data=b"id,expiry_date\n1,2027-01-15\n",
        max_size_bytes=1024,
    )
    assert csv_doc.document_type == DocumentType.CSV

    docx_bytes = _make_zip_bytes({"word/document.xml": b"<w:document/>"})
    docx = validate_and_detect_upload(
        raw_filename="proposal.docx",
        data=docx_bytes,
        max_size_bytes=10240,
    )
    assert docx.document_type == DocumentType.DOCX

    xlsx_bytes = _make_zip_bytes({"xl/workbook.xml": b"<workbook/>"})
    xlsx = validate_and_detect_upload(
        raw_filename="report.xlsx",
        data=xlsx_bytes,
        max_size_bytes=10240,
    )
    assert xlsx.document_type == DocumentType.XLSX


def test_validate_rejects_empty_oversized_spoofed_executable_and_macro_files() -> None:
    with pytest.raises(AppError) as empty_exc:
        validate_and_detect_upload(raw_filename="a.txt", data=b"", max_size_bytes=1024)
    assert empty_exc.value.error_code == "empty_file"

    with pytest.raises(AppError) as big_exc:
        validate_and_detect_upload(raw_filename="a.txt", data=b"x" * 2048, max_size_bytes=1024)
    assert big_exc.value.status_code == 413
    assert big_exc.value.error_code == "file_too_large"

    # Plain text masquerading as PDF must fail content verification.
    with pytest.raises(AppError) as spoof_exc:
        validate_and_detect_upload(
            raw_filename="fake.pdf",
            data=b"not actually a pdf",
            max_size_bytes=1024,
        )
    assert spoof_exc.value.error_code == "file_type_mismatch"

    # Executable header disguised as .txt must fail.
    with pytest.raises(AppError) as exe_exc:
        validate_and_detect_upload(
            raw_filename="notes.txt",
            data=b"MZ\x90\x00executable",
            max_size_bytes=1024,
        )
    assert exe_exc.value.error_code == "unsupported_file_type"

    # Office archive containing VBA macros must be blocked.
    macro_docx = _make_zip_bytes(
        {
            "word/document.xml": b"<w:document/>",
            "word/vbaProject.bin": b"macro-payload",
        }
    )
    with pytest.raises(AppError) as macro_exc:
        validate_and_detect_upload(
            raw_filename="evil.docx",
            data=macro_docx,
            max_size_bytes=10240,
        )
    assert macro_exc.value.error_code == "macro_not_allowed"


async def test_documents_upload_route_enforces_write_permission(app: FastAPI) -> None:
    viewer_ctx = TenantContext(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        role=OrganizationRole.VIEWER,
    )

    async def _viewer() -> TenantContext:
        return viewer_ctx

    async def _noop_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, object())

    app.dependency_overrides[get_tenant_context] = _viewer
    app.dependency_overrides[get_db_session] = _noop_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/api/v1/documents",
            files={"file": ("policy.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 403
        assert resp.json()["error_code"] == "forbidden"
