"""Conversation memory windowing, rolling summarization, follow-up rewriting, and token budgets."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.ingestion.normalizer import normalize_text
from app.llm.chat import LLMProvider
from app.rag.prompts import build_followup_rewrite_messages
from app.rag.retriever import RetrievedChunk

ConversationRole = Literal["user", "assistant"]

_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06ff]")
_REWRITE_PREFIX_RE = re.compile(
    r"^(?:standalone\s+(?:search\s+)?query|rewritten\s+query)\s*:\s*",
    re.IGNORECASE,
)
_MAX_SUMMARY_LINE_CHARS = 160
_CHUNK_HEADER_OVERHEAD_TOKENS = 24


@dataclass(frozen=True, slots=True)
class MemoryTurn:
    """Single historical user or assistant message used to build conversation context."""

    role: ConversationRole
    content: str


@dataclass(frozen=True, slots=True)
class MemoryWindow:
    """Budgeted rolling summary plus recent message window for a conversation."""

    summary: str | None
    recent_turns: tuple[MemoryTurn, ...]
    summarized_count: int
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class FollowupRewriteResult:
    """Outcome and token/cost accounting of follow-up query rewriting."""

    rewritten_query: str
    was_rewritten: bool
    prompt_id: str | None = None
    prompt_version: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively for both English and Persian scripts."""
    stripped = text.strip()
    if not stripped:
        return 0
    persian_chars = len(_PERSIAN_CHAR_RE.findall(stripped))
    chars_per_token = 3.0 if persian_chars > (len(stripped) * 0.25) else 4.0
    return max(1, int((len(stripped) + chars_per_token - 1) // chars_per_token))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    char_limit = max(24, max_tokens * 3)
    if len(text) <= char_limit:
        return text
    return f"{text[: char_limit - 3].rstrip()}..."


def _compact_turn_line(turn: MemoryTurn) -> str:
    label = "User" if turn.role == "user" else "Assistant"
    flat = " ".join(normalize_text(turn.content).split())
    if len(flat) > _MAX_SUMMARY_LINE_CHARS:
        flat = f"{flat[: _MAX_SUMMARY_LINE_CHARS - 3].rstrip()}..."
    return f"- {label}: {flat}"


def build_memory_window(
    all_turns: Sequence[MemoryTurn],
    *,
    existing_summary: str | None = None,
    already_summarized_count: int = 0,
    max_window_messages: int = 6,
    max_memory_tokens: int = 600,
) -> MemoryWindow:
    """Fold older turns into a bounded rolling summary and keep recent turns within budget."""
    total_turns = len(all_turns)
    if total_turns == 0 and not (existing_summary and existing_summary.strip()):
        return MemoryWindow(
            summary=None,
            recent_turns=(),
            summarized_count=0,
            estimated_tokens=0,
        )

    safe_window_limit = max(1, max_window_messages)
    cutoff = max(0, total_turns - safe_window_limit)
    effective_prior_count = min(max(0, already_summarized_count), cutoff)

    summary_lines: list[str] = []
    if existing_summary and existing_summary.strip():
        summary_lines.extend(line.strip() for line in existing_summary.splitlines() if line.strip())

    for older_turn in all_turns[effective_prior_count:cutoff]:
        summary_lines.append(_compact_turn_line(older_turn))

    summary_budget = max(64, max_memory_tokens // 2)
    while summary_lines and estimate_tokens("\n".join(summary_lines)) > summary_budget:
        if len(summary_lines) == 1:
            summary_lines[0] = _truncate_to_tokens(summary_lines[0], summary_budget)
            break
        summary_lines.pop(0)

    updated_summary = "\n".join(summary_lines) if summary_lines else None
    summary_tokens = estimate_tokens(updated_summary) if updated_summary else 0
    remaining_budget = max(0, max_memory_tokens - summary_tokens)

    selected_reversed: list[MemoryTurn] = []
    used_window_tokens = 0
    for turn in reversed(all_turns[cutoff:]):
        turn_tokens = estimate_tokens(turn.content) + 4
        if used_window_tokens + turn_tokens <= remaining_budget:
            selected_reversed.append(turn)
            used_window_tokens += turn_tokens
        elif not selected_reversed and remaining_budget >= 24:
            trimmed = _truncate_to_tokens(turn.content, remaining_budget - 4)
            selected_reversed.append(MemoryTurn(role=turn.role, content=trimmed))
            used_window_tokens += estimate_tokens(trimmed) + 4
            break
        else:
            break

    selected_turns = tuple(reversed(selected_reversed))
    return MemoryWindow(
        summary=updated_summary,
        recent_turns=selected_turns,
        summarized_count=cutoff,
        estimated_tokens=summary_tokens + used_window_tokens,
    )


def format_memory_context(window: MemoryWindow) -> str:
    """Format rolling summary and recent window into a compact text block for prompts."""
    sections: list[str] = []
    if window.summary:
        sections.append(f"Earlier conversation summary:\n{window.summary}")
    if window.recent_turns:
        turn_lines = [
            f"{'User' if t.role == 'user' else 'Assistant'}: {t.content}"
            for t in window.recent_turns
        ]
        sections.append("Recent turns:\n" + "\n".join(turn_lines))
    return "\n\n".join(sections)


async def rewrite_followup_query(
    *,
    query: str,
    window: MemoryWindow,
    llm_provider: LLMProvider,
) -> FollowupRewriteResult:
    """Rewrite a follow-up question into a standalone retrieval query when history exists."""
    history_text = format_memory_context(window)
    if not history_text:
        return FollowupRewriteResult(rewritten_query=query, was_rewritten=False)

    messages, template = build_followup_rewrite_messages(
        query=query,
        history_text=history_text,
    )
    completion = await llm_provider.complete(messages, temperature=0.0, max_tokens=160)

    cleaned = " ".join(completion.content.splitlines()).strip()
    cleaned = cleaned.strip("\"'").strip()
    cleaned = _REWRITE_PREFIX_RE.sub("", cleaned).strip()
    cleaned = cleaned.strip("\"'").strip()

    if len(cleaned) < 2 or len(cleaned) > 1000:
        rewritten = query
        changed = False
    else:
        rewritten = cleaned
        changed = normalize_text(cleaned).lower() != normalize_text(query).lower()

    return FollowupRewriteResult(
        rewritten_query=rewritten,
        was_rewritten=changed,
        prompt_id=template.prompt_id,
        prompt_version=template.version,
        prompt_tokens=completion.usage.prompt_tokens,
        completion_tokens=completion.usage.completion_tokens,
        total_tokens=completion.usage.total_tokens,
        estimated_cost_usd=completion.usage.estimated_cost_usd,
    )


def select_chunks_within_budget(
    chunks: Sequence[RetrievedChunk],
    *,
    max_context_tokens: int,
    reserved_tokens: int = 0,
) -> tuple[list[RetrievedChunk], int]:
    """Deduplicate retrieved chunks and select highest-ranked items within a token budget."""
    if not chunks:
        return [], 0

    available_budget = max(64, max_context_tokens - max(0, reserved_tokens))
    selected: list[RetrievedChunk] = []
    seen_contents: set[str] = set()
    used_tokens = 0

    for chunk in chunks:
        fingerprint = normalize_text(chunk.content).lower()
        if not fingerprint or fingerprint in seen_contents:
            continue
        seen_contents.add(fingerprint)

        chunk_tokens = estimate_tokens(chunk.content) + _CHUNK_HEADER_OVERHEAD_TOKENS
        if used_tokens + chunk_tokens <= available_budget:
            selected.append(chunk)
            used_tokens += chunk_tokens
        elif not selected:
            # Always retain the top-ranked chunk (truncated if needed) so evidence is not dropped.
            trimmed_content = _truncate_to_tokens(
                chunk.content,
                max(32, available_budget - _CHUNK_HEADER_OVERHEAD_TOKENS),
            )
            trimmed_chunk = RetrievedChunk(
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                content=trimmed_content,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                score=chunk.score,
            )
            selected.append(trimmed_chunk)
            used_tokens = estimate_tokens(trimmed_content) + _CHUNK_HEADER_OVERHEAD_TOKENS
            break
        else:
            break

    return selected, used_tokens
