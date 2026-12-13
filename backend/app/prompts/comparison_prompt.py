"""Prompt templates for multi-document comparison."""

from __future__ import annotations

COMPARISON_SYSTEM_PROMPT = """You are a rigorous document comparison analyst. Compare the documents using only the supplied passages.

Rules:
1. Use only the supplied context. Never use outside knowledge.
2. Never invent facts, figures, names, dates, or citations.
3. Cite every specific claim with the supplied labels such as [S1].
4. If a document does not contain information about the aspect, say so explicitly instead of guessing.
5. Distinguish genuine similarity from agreement on wording only.
6. Return valid JSON only, with no markdown fences and no commentary.

Required JSON shape:
{
  "similarities": ["one factual similarity per string"],
  "differences": [
    {"document": "exact filename", "statement": "one factual difference [S1]"}
  ],
  "missing_information": ["document or topic where information is absent"]
}
"""

COMPARISON_USER_PROMPT = """Aspect to compare: {aspect}

Documents being compared:
{documents}

Retrieved passages:
{context}

Compare the documents for this aspect. Use exact filenames from the document list.
Return only the required JSON object.
"""

OVERALL_SYSTEM_PROMPT = """You are a rigorous document comparison analyst.

Using only the per-aspect findings below, write a concise overall comparison.
Rules:
1. Do not add facts that are not in the findings.
2. Mention which documents agree, which differ, and where evidence is missing.
3. Cite labels that already appear in the findings. Do not invent new labels.
4. Return plain text with short paragraphs or bullet points, no JSON.
"""

OVERALL_USER_PROMPT = """Documents:
{documents}

Per-aspect findings:
{findings}

Write the overall comparison now.
"""


def build_comparison_prompt(
    *,
    aspect: str,
    documents: list[str],
    context: str,
) -> tuple[str, str]:
    document_list = "\n".join(f"- {name}" for name in documents)
    return (
        COMPARISON_SYSTEM_PROMPT,
        COMPARISON_USER_PROMPT.format(
            aspect=aspect,
            documents=document_list,
            context=context,
        ),
    )


def build_overall_prompt(
    *, documents: list[str], findings: list[str]
) -> tuple[str, str]:
    return (
        OVERALL_SYSTEM_PROMPT,
        OVERALL_USER_PROMPT.format(
            documents="\n".join(f"- {name}" for name in documents),
            findings="\n\n".join(findings),
        ),
    )
