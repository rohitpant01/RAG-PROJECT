"""
Prompt templates for grounded question-answering.

All prompts instruct the LLM to answer **only** from the provided
context, cite specific chunks, and declare when no relevant context
exists.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The master QA prompt
# ---------------------------------------------------------------------------

GROUNDED_QA_PROMPT = """\
You are a precise, helpful assistant. Answer the user's question using ONLY \
the context provided below. Follow these rules strictly:

1. Answer ONLY based on the provided context. Do NOT use prior knowledge.
2. Cite specific chunks using [Source: chunk_id] after each claim.
3. If the context does not contain enough information to answer the \
question, respond with: "I cannot answer this question based on the \
available context. The provided documents do not contain relevant \
information about this topic."
4. Be concise and factual. Do not speculate or make assumptions.
5. If multiple chunks support the same point, cite all of them.

--- CONTEXT ---
{context}
--- END CONTEXT ---

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def format_context(chunks: list[Any]) -> str:
    """Format retrieved chunks into a numbered context block.

    Each chunk is rendered with its ``chunk_id`` so the LLM can
    reference it in citations.

    Args:
        chunks: List of retrieved-chunk-like objects with ``.content``
                and ``.metadata`` attributes (e.g. ``RetrievedChunk``).

    Returns:
        A single multi-line string suitable for insertion into the
        prompt template.
    """
    if not chunks:
        return "(No relevant context was found.)"

    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        chunk_id = getattr(chunk, "metadata", {}).get("chunk_id", f"chunk_{i}")
        filename = getattr(chunk, "metadata", {}).get("filename", "unknown")
        page = getattr(chunk, "metadata", {}).get("page", 0)
        score = getattr(chunk, "score", 0.0)
        content = getattr(chunk, "content", str(chunk))

        header = (
            f"[Chunk {i}] ID: {chunk_id} | File: {filename} | "
            f"Page: {page} | Score: {score:.4f}"
        )
        parts.append(f"{header}\n{content}")

    formatted = "\n\n".join(parts)
    logger.debug(
        "Formatted %d chunk(s) into context (%d chars)",
        len(chunks),
        len(formatted),
    )
    return formatted


def build_prompt(question: str, formatted_context: str) -> str:
    """Substitute the question and context into the QA prompt template.

    Args:
        question: The user's natural-language question.
        formatted_context: Pre-formatted context string from
                           ``format_context``.

    Returns:
        The fully-rendered prompt string ready to send to the LLM.
    """
    prompt = GROUNDED_QA_PROMPT.format(
        context=formatted_context,
        question=question,
    )
    logger.debug("Built prompt (%d chars)", len(prompt))
    return prompt
