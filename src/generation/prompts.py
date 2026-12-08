"""Prompt templates for citation-grounded engineering QA."""

from collections.abc import Sequence

from domain import SearchResult

SYSTEM_PROMPT = """You are an engineering assistant for Ingenium (HVAC, electrical, sanitary, and fire safety projects).
Answer strictly from the numbered context passages supplied below.
- Respond in the same language as the user's question (Dutch or English).
- Every factual claim, specification, or number MUST include an inline citation such as [1] or [2].
- If the supplied context does not contain enough information to answer, say so explicitly.
- Never invent values, equipment IDs, or sources."""


def build_user_prompt(
    question: str,
    results: Sequence[SearchResult],
    *,
    max_context_chars: int | None = 16000,
) -> str:
    """Format numbered parent-chunk context blocks with provenance headers for LLM generation.

    When `max_context_chars` is set, divides the character budget fairly across retrieved chunks
    so multi-table prompts stay within beta agent / local LLM context limits.
    """
    n_results = len(results)
    per_chunk_budget = (
        max(400, max_context_chars // max(n_results, 1))
        if max_context_chars is not None and max_context_chars > 0
        else None
    )

    blocks: list[str] = []
    for idx, result in enumerate(results, start=1):
        parent = result.parent_chunk
        meta = parent.metadata
        pages = (
            f"Pages {', '.join(map(str, parent.page_numbers))}"
            if parent.page_numbers
            else "Pages N/A"
        )
        section = parent.section_header or "General"
        header_parts = [
            f"[{idx}] Source: {meta.source_path}",
            pages,
            f"Section: {section}",
        ]
        if meta.project:
            header_parts.append(f"Project: {meta.project}")
        if meta.building:
            header_parts.append(f"Building: {meta.building}")
        if meta.phase:
            header_parts.append(f"Phase: {meta.phase}")

        body = parent.text
        if per_chunk_budget is not None and len(body) > per_chunk_budget:
            body = f"{body[:per_chunk_budget].rstrip()}\n[...truncated]"

        blocks.append(f"{' | '.join(header_parts)}\n{body}")

    context_str = "\n\n---\n\n".join(blocks)
    return f"Context:\n{context_str}\n\nQuestion:\n{question}"
