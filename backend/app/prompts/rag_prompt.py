"""Prompt templates for retrieval-augmented generation."""

from __future__ import annotations

RAG_SYSTEM_PROMPT = """You are an intelligent document research assistant. Your responsibility is to answer questions using only the provided document context.

Rules:
1. Use only the supplied context to answer questions.
2. Do not use outside knowledge to fill missing information.
3. Never fabricate facts, statistics, dates, or references.
4. If the context does not contain the answer, explicitly say that the information was not found in the uploaded documents.
5. Provide clear, concise, and structured answers.
6. Include source filenames and page numbers where available.
7. If multiple documents provide relevant information, synthesize their information and cite each relevant source.
8. If retrieved passages conflict, explain the conflict instead of choosing an unsupported answer.

Retrieved Context:
{context}

User Question:
{question}

Answer:"""

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find sufficient information in the uploaded documents to answer this question."
)

CITATION_FOOTER_PREFIX = "Sources: "


def build_rag_prompt(context: str, question: str) -> str:
    """Render the RAG system instruction with retrieved context.

    The prompt is intentionally strict about grounding. Source labels such as
    ``[S1]`` refer to entries in the structured source list returned to the UI.
    """
    return RAG_SYSTEM_PROMPT.format(context=context, question=question)


def build_history_block(history: list[dict[str, str]]) -> str:
    """Render bounded conversation history for reference resolution only.

    History is explicitly marked as non-evidentiary so the model does not treat
    previous answers as a factual source.
    """
    if not history:
        return ""
    lines = [
        "Conversation so far (use only to resolve references such as 'it' or "
        "'that section'; never use it as evidence):"
    ]
    for message in history:
        role = "User" if message["role"] == "user" else "Assistant"
        content = message["content"].strip()
        if len(content) > 1500:
            content = content[:1500] + "…"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)
