"""Performance benchmarks validating 50-page PDF ingestion and warm RAG query p95 targets."""

import time
import uuid
from typing import cast

import pymupdf
from app.auth.roles import OrganizationRole
from app.core.config import Settings
from app.db.tenant import TenantContext
from app.evals.metrics import compute_percentile
from app.evals.runner import (
    DeterministicLexicalEmbeddingProvider,
    GroundedEvalLLMProvider,
    InMemoryKeywordRetriever,
    InMemoryVectorRetriever,
)
from app.ingestion.chunker import StructurePreservingChunker
from app.ingestion.extractors import PdfExtractor
from app.rag.reranker import LexicalCrossTermReranker
from app.rag.retriever import RetrievedChunk
from app.rag.schemas import RagQueryRequest
from app.rag.service import RagService
from sqlalchemy.ext.asyncio import AsyncSession


class _NoopSession:
    def add(self, _entity: object) -> None:
        return None

    async def commit(self) -> None:
        return None


def _generate_50_page_pdf_bytes() -> bytes:
    pdf = pymupdf.open()
    try:
        for page_num in range(1, 51):
            page = pdf.new_page()
            body = (
                f"Section {page_num}: Enterprise Policy Clause {page_num}\n\n"
                f"Agreement REF-{page_num:04d} defines service uptime SLA 99.9%, "
                f"security compliance review cycles, and renewal notice period of 30 days. "
                f"Page {page_num} confirms audit retention and quarterly operational governance "
                f"controls across all organization business units.\n\n"
                f"Renewal expiry date: 2027-01-{(page_num % 28) + 1:02d}."
            )
            page.insert_text((56, 64), body)
        return bytes(pdf.tobytes())
    finally:
        pdf.close()


async def test_50_page_text_pdf_ingestion_meets_60s_target() -> None:
    pdf_bytes = _generate_50_page_pdf_bytes()
    embedder = DeterministicLexicalEmbeddingProvider()

    started = time.perf_counter()
    extracted = PdfExtractor().extract(pdf_bytes)
    chunks = StructurePreservingChunker(max_chars=700, overlap_chars=80).chunk_document(extracted)
    embed_batch = await embedder.embed_texts([chunk.content for chunk in chunks])
    elapsed_seconds = time.perf_counter() - started

    assert extracted.page_count == 50
    assert len(chunks) >= 50
    assert len(embed_batch.vectors) == len(chunks)
    assert elapsed_seconds <= 60.0


async def test_warm_rag_query_p95_latency_meets_8s_target(test_settings: Settings) -> None:
    pdf_bytes = _generate_50_page_pdf_bytes()
    embedder = DeterministicLexicalEmbeddingProvider()
    extracted = PdfExtractor().extract(pdf_bytes)
    chunks = StructurePreservingChunker(max_chars=700, overlap_chars=80).chunk_document(extracted)
    embed_batch = await embedder.embed_texts([chunk.content for chunk in chunks])

    doc_id = uuid.uuid4()
    dense = InMemoryVectorRetriever()
    keyword = InMemoryKeywordRetriever()
    for chunk, vec in zip(chunks, embed_batch.vectors, strict=True):
        rc = RetrievedChunk(
            document_id=doc_id,
            filename="enterprise_50p_handbook.pdf",
            chunk_id=uuid.uuid4(),
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            score=1.0,
        )
        dense.index(rc, vec)
        keyword.index(rc)

    rag = RagService(
        session=cast(AsyncSession, _NoopSession()),
        tenant=TenantContext(
            user_id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            role=OrganizationRole.VIEWER,
        ),
        settings=test_settings,
        embedding_provider=embedder,
        llm_provider=GroundedEvalLLMProvider(),
        retriever=dense,
        keyword_retriever=keyword,
        reranker=LexicalCrossTermReranker(),
    )

    latencies_ms: list[float] = []
    for idx in range(1, 26):
        response = await rag.query(
            RagQueryRequest(
                query=f"What is the renewal notice period and SLA for REF-{idx:04d}?",
                top_k=5,
                min_score=0.15,
                retrieval_mode="hybrid",
                use_reranker=True,
            )
        )
        assert response.grounded is True
        latencies_ms.append(response.latency_ms)

    p95_ms = compute_percentile(latencies_ms, 95.0)
    assert p95_ms <= 8000.0
