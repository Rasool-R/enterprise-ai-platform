"""Grounded RAG prompt construction backed by versioned prompt files."""

import re
from collections.abc import Sequence

from app.ingestion.normalizer import DetectedLanguage
from app.llm.chat import ChatMessage
from app.prompts.registry import PromptTemplate, get_prompt
from app.rag.retriever import RetrievedChunk

INSUFFICIENT_EVIDENCE_TOKEN = "INSUFFICIENT_EVIDENCE"  # noqa: S105
RAG_QA_PROMPT_ID = "rag_grounded_qa"
FOLLOWUP_REWRITE_PROMPT_ID = "followup_rewrite"

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


def get_rag_qa_prompt(version: str | None = None) -> PromptTemplate:
    """Return the active versioned grounded QA prompt template."""
    return get_prompt(RAG_QA_PROMPT_ID, version=version)


def get_followup_rewrite_prompt(version: str | None = None) -> PromptTemplate:
    """Return the active versioned follow-up query rewriting prompt template."""
    return get_prompt(FOLLOWUP_REWRITE_PROMPT_ID, version=version)


def build_rag_messages(
    *,
    query: str,
    chunks: Sequence[RetrievedChunk],
    memory_context: str | None = None,
    prompt_version: str | None = None,
) -> list[ChatMessage]:
    """Assemble system and user messages from the versioned grounded QA template."""
    template = get_rag_qa_prompt(version=prompt_version)
    source_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        section_attr = f' section="{chunk.section_title}"' if chunk.section_title else ""
        header = (
            f'<source id="{idx}" filename="{chunk.filename}" '
            f'page="{chunk.page_number}"{section_attr}>'
        )
        source_blocks.append(f"{header}\n{chunk.content}\n</source>")

    evidence_text = "\n\n".join(source_blocks)
    conversation_section = (
        f"<conversation_context>\n{memory_context.strip()}\n</conversation_context>\n\n"
        if memory_context and memory_context.strip()
        else ""
    )

    system_content = template.system_template.format(insufficient_token=INSUFFICIENT_EVIDENCE_TOKEN)
    user_content = template.user_template.format(
        conversation_section=conversation_section,
        evidence_text=evidence_text,
        query=query,
    )
    return [
        ChatMessage(role="system", content=system_content),
        ChatMessage(role="user", content=user_content),
    ]


def build_followup_rewrite_messages(
    *,
    query: str,
    history_text: str,
    prompt_version: str | None = None,
) -> tuple[list[ChatMessage], PromptTemplate]:
    """Assemble messages for standalone follow-up query rewriting."""
    template = get_followup_rewrite_prompt(version=prompt_version)
    user_content = template.user_template.format(
        history_text=history_text.strip(),
        query=query.strip(),
    )
    messages = [
        ChatMessage(role="system", content=template.system_template),
        ChatMessage(role="user", content=user_content),
    ]
    return messages, template


def extract_cited_indices(answer: str, *, max_index: int) -> list[int]:
    """Return deduplicated 1-based citation indices referenced in the LLM answer."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_MARKER_RE.finditer(answer):
        idx = int(match.group(1))
        if 1 <= idx <= max_index and idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def insufficient_evidence_message(language: DetectedLanguage) -> str:
    """Return a clear, user-facing refusal message when evidence is insufficient."""
    if language == "fa":
        return "شواهد کافی در اسناد موجود این سازمان برای پاسخ دقیق و مستند به این پرسش یافت نشد."
    return (
        "Insufficient evidence was found in the organization's indexed documents "
        "to answer this question reliably."
    )
