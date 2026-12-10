"""Database integration tests for DOCX, XLSX, and CSV end-to-end ingestion."""

import io

import docx
import openpyxl
import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.db


def _make_docx() -> bytes:
    doc = docx.Document()
    doc.add_heading("Section 1: Security Policy", level=1)
    doc.add_paragraph("Multi-factor authentication is mandatory for all administrators.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_xlsx() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Renewals"
    ws.append(["Contract", "Expiry"])
    ws.append(["Cloud SLA", "2027-02-01"])
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


async def test_docx_xlsx_and_csv_upload_and_ingest_end_to_end(db_client: AsyncClient) -> None:
    reg = await db_client.post(
        "/api/v1/auth/register",
        json={
            "email": "multiformat@example.com",
            "password": "StrongPassword123!",
            "full_name": "Format Tester",
            "organization_name": "MultiFormat Corp",
            "organization_slug": "multiformat-corp",
        },
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['tokens']['access_token']}"}

    samples = [
        (
            "policy.docx",
            _make_docx(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
            "Multi-factor authentication",
        ),
        (
            "renewals.xlsx",
            _make_xlsx(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "xlsx",
            "2027-02-01",
        ),
        (
            "vendors.csv",
            b"vendor,owner\nAlpha Cloud,ops@acme.example\n",
            "text/csv",
            "csv",
            "ops@acme.example",
        ),
    ]

    for filename, payload, mime, expected_type, expected_snippet in samples:
        upload = await db_client.post(
            "/api/v1/documents",
            headers=headers,
            files={"file": (filename, payload, mime)},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["id"]
        assert upload.json()["document_type"] == expected_type

        ingested = await db_client.post(f"/api/v1/documents/{doc_id}/ingest", headers=headers)
        assert ingested.status_code == 200
        assert ingested.json()["status"] == "ready"
        assert ingested.json()["doc_metadata"]["chunk_count"] >= 1

        chunks = await db_client.get(f"/api/v1/documents/{doc_id}/chunks", headers=headers)
        assert chunks.status_code == 200
        combined = "\n".join(c["content"] for c in chunks.json())
        assert expected_snippet in combined
