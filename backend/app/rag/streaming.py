"""Server-Sent Events (SSE) helpers for citation-verified RAG streaming."""

import json
from collections.abc import AsyncIterator
from typing import Any

from app.rag.schemas import RagQueryResponse

_STREAM_CHUNK_WORDS = 8


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize one Server-Sent Events frame with a UTF-8 JSON payload."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


async def stream_verified_rag_response(
    response: RagQueryResponse,
) -> AsyncIterator[str]:
    """Emit status, progressive verified answer deltas, final payload, and done frame."""
    yield format_sse_event(
        "status",
        {
            "stage": "streaming",
            "retrieval_mode": response.retrieval_mode,
            "reranked": response.reranked,
        },
    )

    words = response.answer.split(" ")
    for idx in range(0, len(words), _STREAM_CHUNK_WORDS):
        segment = " ".join(words[idx : idx + _STREAM_CHUNK_WORDS])
        prefix = "" if idx == 0 else " "
        yield format_sse_event("delta", {"text": f"{prefix}{segment}"})

    yield format_sse_event("final", response.model_dump(mode="json"))
    yield format_sse_event("done", {"grounded": response.grounded})
