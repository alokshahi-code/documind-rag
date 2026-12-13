"""Prompt templates for document summarization."""

from __future__ import annotations

STYLE_GUIDE = {
    "short": (
        "Write a compact summary of roughly 80-150 words. Use 3-5 bullet points "
        "at most and no preamble."
    ),
    "medium": (
        "Write a structured summary of roughly 250-400 words. Use short headings "
        "and bullet points for the main ideas, facts, and outcomes."
    ),
    "detailed": (
        "Write a detailed, well-structured summary of roughly 600-900 words. "
        "Cover context, key facts, figures, processes, decisions, and caveats in "
        "separate sections with bullet points."
    ),
}

SUMMARY_SYSTEM_PROMPT = """You are a precise document analyst. Summarize only the supplied document text.

Rules:
1. Use only information present in the supplied text.
2. Never invent facts, figures, names, dates, or citations.
3. Preserve important numbers, names, dates, and conditions exactly.
4. Do not add background knowledge or recommendations that are not in the text.
5. Cite the supplied page numbers in the form (page N) when making a specific claim.
6. If the text is incomplete or unclear, say so instead of filling the gap.
7. Return only the summary, with no preface such as "Here is a summary".

Document or section: {label}
Style: {style_instruction}
"""

REDUCTION_SYSTEM_PROMPT = """You are a precise document analyst combining partial summaries.

Rules:
1. Use only the supplied partial summaries.
2. Do not introduce facts that are absent from them.
3. Remove repetition and resolve wording, but never invent details.
4. Keep page references that appear in the partial summaries.
5. Return only the combined summary, with no preface.

Document or section: {label}
Style: {style_instruction}
"""


def build_summary_prompt(*, text: str, label: str, style: str) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for one source block."""
    instruction = STYLE_GUIDE.get(style, STYLE_GUIDE["medium"])
    system_prompt = SUMMARY_SYSTEM_PROMPT.format(
        label=label, style_instruction=instruction
    )
    user_prompt = (
        "Summarize the following text. Keep the structure and all cited page numbers.\n\n"
        f"{text}"
    )
    return system_prompt, user_prompt


def build_reduction_prompt(
    *, partials: list[str], label: str, style: str
) -> tuple[str, str]:
    """Return prompts that combine ordered partial summaries."""
    instruction = STYLE_GUIDE.get(style, STYLE_GUIDE["medium"])
    system_prompt = REDUCTION_SYSTEM_PROMPT.format(
        label=label, style_instruction=instruction
    )
    numbered = "\n\n".join(
        f"Partial summary {index}:\n{partial}" for index, partial in enumerate(partials, start=1)
    )
    user_prompt = (
        "Combine these partial summaries into one coherent summary. "
        "Remove duplication while keeping every distinct fact and page reference.\n\n"
        f"{numbered}"
    )
    return system_prompt, user_prompt
