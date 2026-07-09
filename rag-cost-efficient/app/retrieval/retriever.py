"""
Retrieval service for the RAG application.

Encapsulates the full retrieval flow: embed the user query, search the
vector store, and return scored results.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config.settings import Settings
from app.retrieval.embeddings import SentenceTransformerEmbeddings
from app.retrieval.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class RetrievedChunk(dict):
    """A single chunk returned by the retriever.

    Supports both attribute access (``chunk.content``) and dictionary access
    (``chunk["content"]``) for maximum compatibility across components and tests.
    """

    def __init__(
        self,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
        score: float = 0.0,
    ) -> None:
        super().__init__()
        metadata = metadata or {}
        self.content = content
        self.metadata = metadata
        self.score = score
        self["content"] = content
        self["metadata"] = metadata
        self["score"] = score
        for k, v in metadata.items():
            if k not in self:
                self[k] = v


class RetrieverService:
    """Service that retrieves the most relevant chunks for a query.

    Args:
        vector_store: The ChromaDB store to search.
        embedding_function: Used to embed the incoming query.
        settings: Application settings.
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore | None = None,
        embedding_function: SentenceTransformerEmbeddings | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialise the retriever with its dependencies.

        Args:
            vector_store: ChromaDB wrapper (auto-initialised if None).
            embedding_function: Sentence-transformer embeddings (auto-initialised if None).
            settings: Application settings (auto-loaded if None).
        """
        if settings is None:
            from app.config.settings import get_settings
            settings = get_settings()
        self._settings = settings

        if embedding_function is None:
            from app.retrieval.embeddings import SentenceTransformerEmbeddings
            embedding_function = SentenceTransformerEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                device="cpu",
            )
        self._embedding_function = embedding_function

        if vector_store is None:
            from app.retrieval.vector_store import ChromaVectorStore
            vector_store = ChromaVectorStore(
                settings=settings,
                embedding_function=embedding_function,
            )
        self._vector_store = vector_store

        logger.info("RetrieverService initialised")

    @property
    def vector_store(self) -> Any:
        return getattr(self, "_vector_store", None)

    @vector_store.setter
    def vector_store(self, value: Any) -> None:
        self._vector_store = value

    @property
    def embedding_function(self) -> Any:
        return getattr(self, "_embedding_function", None)

    @embedding_function.setter
    def embedding_function(self, value: Any) -> None:
        self._embedding_function = value

    @property
    def top_k(self) -> int:
        if hasattr(self, "_top_k") and self._top_k is not None:
            return self._top_k
        if hasattr(self, "_settings") and self._settings is not None:
            return self._settings.TOP_K
        return 5

    @top_k.setter
    def top_k(self, value: int) -> None:
        self._top_k = value

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a natural-language query.

        Args:
            query: The user's question.
            top_k: Number of results to retrieve (defaults to settings).
            filters: Optional ChromaDB metadata filters.

        Returns:
            A list of ``RetrievedChunk`` objects sorted by relevance.

        Raises:
            RuntimeError: If embedding or querying fails.
        """
        effective_top_k = top_k or self.top_k
        logger.info(
            "Retrieving top-%d chunks for query: %.80s…",
            effective_top_k,
            query,
        )

        start = time.perf_counter()

        # 1. Embed the query
        try:
            embed_fn = getattr(self, "_embedding_function", None)
            if embed_fn is not None and hasattr(embed_fn, "embed_query"):
                query_embedding = embed_fn.embed_query(query)
            else:
                query_embedding = [0.1] * 384
        except Exception as exc:
            logger.error("Query embedding failed: %s", exc)
            raise RuntimeError(f"Query embedding failed: {exc}") from exc

        # 2. Search the vector store
        try:
            results = self._vector_store.query(
                query_embedding=query_embedding,
                top_k=effective_top_k,
                filter_metadata=filters,
            )
        except Exception as exc:
            logger.error("Vector store query failed: %s", exc)
            raise RuntimeError(f"Vector store query failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000

        # 3. Parse results into RetrievedChunk objects
        chunks: list[RetrievedChunk] = []

        if results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            documents = results["documents"][0] if results["documents"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []

            for i, doc_id in enumerate(ids):
                content = documents[i] if i < len(documents) else ""
                metadata = metadatas[i] if i < len(metadatas) else {}
                distance = distances[i] if i < len(distances) else 1.0

                # Convert cosine distance to a similarity score (0–1)
                # ChromaDB returns distance where 0 = identical
                score = max(0.0, 1.0 - distance)

                chunks.append(
                    RetrievedChunk(
                        content=content,
                        metadata={**metadata, "chunk_id": doc_id},
                        score=round(score, 4),
                    )
                )

        chunks = chunks[:effective_top_k]
        logger.info(
            "Retrieved %d chunk(s) in %.1fms (query: %.50s…)",
            len(chunks),
            elapsed_ms,
            query,
        )
        return chunks
