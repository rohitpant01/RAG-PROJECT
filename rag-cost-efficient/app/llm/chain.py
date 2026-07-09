"""
RAG chain — the core query orchestrator.

Ties together retrieval, prompt building, LLM generation, and citation
parsing into a single ``RAGChain.query()`` call that returns a fully
populated ``QueryResponse``.
"""

import logging
import re
import time
from typing import Any, Optional

from app.config.settings import Settings
from app.llm.prompts import build_prompt, format_context
from app.llm.provider import BaseLLMProvider
from app.models.schemas import Citation, QueryResponse
from app.retrieval.retriever import RetrieverService
from app.utils.metrics import MetricsCollector

logger = logging.getLogger(__name__)


def parse_citations(
    answer: str,
    chunks: list[Any],
) -> list[Citation]:
    """Extract ``Citation`` objects from the LLM answer.

    Looks for ``[Source: <chunk_id>]`` patterns in the answer and
    matches them against the provided chunks.  Chunks that are
    referenced produce a ``Citation``; unreferenced chunks are still
    included as implicit citations if they contributed to context.

    Args:
        answer: The raw LLM-generated answer text.
        chunks: List of ``RetrievedChunk`` objects used as context.

    Returns:
        A deduplicated list of ``Citation`` objects.
    """
    # Build a lookup from chunk_id -> chunk
    chunk_map: dict[str, Any] = {}
    for chunk in chunks:
        cid = getattr(chunk, "metadata", {}).get("chunk_id", "")
        if cid:
            chunk_map[cid] = chunk

    # Find explicit citations in the answer text
    cited_ids: list[str] = re.findall(
        r"\[Source:\s*([a-fA-F0-9]+)\]", answer
    )

    citations: list[Citation] = []
    seen: set[str] = set()

    # First, add explicitly cited chunks
    for cid in cited_ids:
        if cid in seen:
            continue
        seen.add(cid)
        chunk = chunk_map.get(cid)
        if chunk:
            meta = getattr(chunk, "metadata", {})
            content = getattr(chunk, "content", "")
            snippet = content[:200] + "…" if len(content) > 200 else content
            citations.append(
                Citation(
                    chunk_id=cid,
                    document_id=meta.get("document_id", ""),
                    filename=meta.get("filename", "unknown"),
                    page=meta.get("page", 0),
                    content_snippet=snippet,
                    relevance_score=getattr(chunk, "score", 0.0),
                )
            )

    # Then, add remaining chunks as implicit citations
    for cid, chunk in chunk_map.items():
        if cid in seen:
            continue
        seen.add(cid)
        meta = getattr(chunk, "metadata", {})
        content = getattr(chunk, "content", "")
        snippet = content[:200] + "…" if len(content) > 200 else content
        citations.append(
            Citation(
                chunk_id=cid,
                document_id=meta.get("document_id", ""),
                filename=meta.get("filename", "unknown"),
                page=meta.get("page", 0),
                content_snippet=snippet,
                relevance_score=getattr(chunk, "score", 0.0),
            )
        )

    logger.debug(
        "Parsed %d citation(s) (%d explicit, %d implicit)",
        len(citations),
        len(cited_ids),
        len(citations) - len(set(cited_ids) & set(chunk_map.keys())),
    )
    return citations


class RAGChain:
    """Orchestrates the full retrieval-augmented generation flow.

    Retrieve → format context → build prompt → LLM generate → parse
    citations → return ``QueryResponse``.

    Args:
        retriever: The retrieval service.
        llm_provider: The LLM generation backend.
        settings: Application settings.
    """

    def __init__(
        self,
        retriever: RetrieverService | None = None,
        llm_provider: BaseLLMProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialise the RAG chain.

        Args:
            retriever: RetrieverService instance (auto-initialised if None).
            llm_provider: Concrete LLM provider (auto-initialised if None).
            settings: Application settings (auto-loaded if None).
        """
        if settings is None:
            from app.config.settings import get_settings
            settings = get_settings()
        self._settings = settings

        if retriever is None:
            from app.retrieval.retriever import RetrieverService
            retriever = RetrieverService(settings=settings)
        self._retriever = retriever

        if llm_provider is None:
            from app.llm.provider import LLMProviderFactory
            llm_provider = LLMProviderFactory.create(settings=settings)
        self._llm = llm_provider

        self._metrics = MetricsCollector()
        logger.info("RAGChain initialised")

    def query(
        self,
        question: str,
        top_k: int | None = None,
        filters: Optional[dict[str, Any]] = None,
    ) -> QueryResponse:
        """Execute a full RAG query.

        Args:
            question: The user's natural-language question.
            top_k: Number of chunks to retrieve (overrides settings).
            filters: Optional metadata filters for retrieval.

        Returns:
            A ``QueryResponse`` with the answer, citations, and timing.

        Raises:
            RuntimeError: If retrieval or generation fails critically.
        """
        total_start = time.perf_counter()
        effective_top_k = top_k or self._settings.TOP_K
        logger.info(
            "RAG query (top_k=%d): %.100s…", effective_top_k, question
        )

        # --- 1. Retrieve ---
        retrieval_start = time.perf_counter()
        try:
            chunks = self._retriever.retrieve(
                query=question,
                top_k=effective_top_k,
                filters=filters,
            )
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc)
            raise RuntimeError(f"Retrieval failed: {exc}") from exc
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        # --- 2. Handle empty context ---
        if not chunks:
            logger.warning("No chunks retrieved for query")
            total_ms = (time.perf_counter() - total_start) * 1000
            no_context_answer = (
                "I cannot answer this question based on the available context. "
                "No relevant documents were found in the knowledge base."
            )
            self._metrics.record_query(
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=total_ms,
                tokens=0,
                chunks=0,
            )
            return QueryResponse(
                answer=no_context_answer,
                citations=[],
                retrieval_time_ms=round(retrieval_ms, 2),
                generation_time_ms=0.0,
                total_time_ms=round(total_ms, 2),
                tokens_used=0,
                chunks_retrieved=0,
                model_used=self._settings.LLM_PROVIDER,
            )

        # --- 3. Format context & build prompt ---
        formatted = format_context(chunks)
        prompt = build_prompt(question, formatted)
        logger.debug("Prompt built: %d chars", len(prompt))

        # --- 4. Generate ---
        generation_start = time.perf_counter()
        try:
            llm_response = self._llm.generate(prompt)
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            raise RuntimeError(f"LLM generation failed: {exc}") from exc
        generation_ms = (time.perf_counter() - generation_start) * 1000

        # --- 5. Parse citations ---
        citations = parse_citations(llm_response.text, chunks)

        total_ms = (time.perf_counter() - total_start) * 1000

        # --- 6. Record metrics ---
        self._metrics.record_query(
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            tokens=llm_response.tokens_used,
            chunks=len(chunks),
        )

        response = QueryResponse(
            answer=llm_response.text,
            citations=citations,
            retrieval_time_ms=round(retrieval_ms, 2),
            generation_time_ms=round(generation_ms, 2),
            total_time_ms=round(total_ms, 2),
            tokens_used=llm_response.tokens_used,
            chunks_retrieved=len(chunks),
            model_used=llm_response.model,
        )
        logger.info(
            "RAG query complete: %d chunks, %d tokens, %.1fms total",
            len(chunks),
            llm_response.tokens_used,
            total_ms,
        )
        return response
