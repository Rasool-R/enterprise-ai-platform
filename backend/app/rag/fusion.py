"""Reciprocal Rank Fusion (RRF) for combining dense and keyword retrieval lists."""

import uuid
from collections.abc import Sequence

from app.rag.retriever import RetrievedChunk


def fuse_reciprocal_rank(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Combine multiple ranked chunk lists via RRF and normalize scores into (0, 1]."""
    if k < 1:
        raise ValueError("RRF constant k must be at least 1.")

    non_empty_indices = [idx for idx, items in enumerate(ranked_lists) if items]
    if not non_empty_indices:
        return []

    if weights is not None:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights length must match ranked_lists length.")
        resolved_weights = [float(w) for w in weights]
    else:
        resolved_weights = [1.0] * len(ranked_lists)

    max_possible = sum(
        resolved_weights[idx] / (k + 1.0)
        for idx in non_empty_indices
        if resolved_weights[idx] > 0.0
    )
    if max_possible <= 0.0:
        return []

    rrf_scores: dict[uuid.UUID, float] = {}
    best_chunk: dict[uuid.UUID, RetrievedChunk] = {}

    for list_idx in non_empty_indices:
        weight = resolved_weights[list_idx]
        if weight <= 0.0:
            continue
        seen_in_list: set[uuid.UUID] = set()
        rank = 0
        for chunk in ranked_lists[list_idx]:
            if chunk.chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk.chunk_id)
            rank += 1
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (weight / (k + rank))
            if chunk.chunk_id not in best_chunk or chunk.score > best_chunk[chunk.chunk_id].score:
                best_chunk[chunk.chunk_id] = chunk

    fused: list[RetrievedChunk] = []
    for chunk_id, raw_score in rrf_scores.items():
        base = best_chunk[chunk_id]
        normalized_score = min(1.0, round(raw_score / max_possible, 6))
        fused.append(
            RetrievedChunk(
                document_id=base.document_id,
                filename=base.filename,
                chunk_id=base.chunk_id,
                chunk_index=base.chunk_index,
                content=base.content,
                page_number=base.page_number,
                section_title=base.section_title,
                char_start=base.char_start,
                char_end=base.char_end,
                score=normalized_score,
            )
        )

    fused.sort(key=lambda item: (-item.score, item.chunk_index))
    if top_k is not None:
        return fused[:top_k]
    return fused
