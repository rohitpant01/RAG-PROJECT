"""
ChromaDB vector store wrapper for the RAG application.

Manages a persistent ChromaDB collection — creating it on first use,
adding chunks with pre-computed embeddings, querying by vector
similarity, and retrieving collection-level statistics.
"""

import logging
from typing import Any, Optional

import chromadb

# Suppress noisy/broken PostHog telemetry warnings from ChromaDB
try:
    from chromadb.telemetry.product.posthog import Posthog

    Posthog.capture = lambda self, event: None
except Exception:
    pass

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """High-level wrapper around a single ChromaDB persistent collection.

    Args:
        settings: Application settings containing persist dir and
                  collection name.
        embedding_function: Not used for storage (we pass raw vectors),
                            but kept for interface consistency.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_function: Any = None,
    ) -> None:
        """Initialise the persistent ChromaDB client and collection.

        Args:
            settings: Application settings (auto-loaded if None).
            embedding_function: Optional; reserved for future use.

        Raises:
            RuntimeError: If ChromaDB cannot initialise.
        """
        if settings is None:
            from app.config.settings import get_settings
            settings = get_settings()
        self._settings = settings
        self._embedding_function = embedding_function

        try:
            self._client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR
            )
            self._collection = self._client.get_or_create_collection(
                name=settings.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "ChromaDB collection '%s' ready (persist=%s, count=%d)",
                settings.COLLECTION_NAME,
                settings.CHROMA_PERSIST_DIR,
                self._collection.count(),
            )
        except Exception as exc:
            logger.error("Failed to initialise ChromaDB: %s", exc)
            raise RuntimeError(
                f"ChromaDB initialisation failed: {exc}"
            ) from exc

    # ------------------------------------------------------------------ #
    # Collection management
    # ------------------------------------------------------------------ #

    def get_or_create_collection(self) -> chromadb.Collection:
        """Return the underlying ChromaDB collection handle.

        Returns:
            The active ``chromadb.Collection``.
        """
        return self._collection

    # ------------------------------------------------------------------ #
    # Write operations
    # ------------------------------------------------------------------ #

    def add_chunks(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Add chunks with pre-computed embeddings to the collection.

        Uses ``upsert`` so re-running with the same IDs is safe.

        Args:
            ids: Unique identifiers (SHA-256 content hashes).
            embeddings: Pre-computed embedding vectors.
            documents: Raw text of each chunk.
            metadatas: Metadata dicts for each chunk.

        Raises:
            RuntimeError: If the ChromaDB upsert fails.
        """
        if not ids:
            logger.debug("add_chunks called with empty list — skipping")
            return

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info("Upserted %d chunk(s) into ChromaDB", len(ids))
        except Exception as exc:
            logger.error("ChromaDB upsert failed: %s", exc)
            raise RuntimeError(f"ChromaDB upsert failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Read operations
    # ------------------------------------------------------------------ #

    def get_existing_ids(self) -> set[str]:
        """Return the set of all document IDs in the collection.

        Returns:
            A ``set`` of string IDs.
        """
        try:
            result = self._collection.get(include=[])
            ids = set(result["ids"]) if result["ids"] else set()
            logger.debug("Retrieved %d existing ID(s) from collection", len(ids))
            return ids
        except Exception as exc:
            logger.error("Failed to retrieve existing IDs: %s", exc)
            return set()

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Perform a similarity search against the collection.

        Args:
            query_embedding: The query vector.
            top_k: Number of results to return.
            filter_metadata: Optional ChromaDB ``where`` filter dict.

        Returns:
            Raw ChromaDB query result dict with keys ``ids``,
            ``documents``, ``metadatas``, ``distances``.

        Raises:
            RuntimeError: If the query fails.
        """
        try:
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if filter_metadata:
                kwargs["where"] = filter_metadata

            results = self._collection.query(**kwargs)
            n_found = len(results["ids"][0]) if results["ids"] else 0
            logger.debug("ChromaDB query returned %d result(s)", n_found)
            return results
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            raise RuntimeError(f"ChromaDB query failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Stats & maintenance
    # ------------------------------------------------------------------ #

    def get_collection_stats(self) -> dict[str, Any]:
        """Return basic statistics about the collection.

        Returns:
            A dict with ``count``, ``name``, and ``status`` keys.
        """
        try:
            count = self._collection.count()
            return {
                "count": count,
                "name": self._settings.COLLECTION_NAME,
                "status": "healthy",
            }
        except Exception as exc:
            logger.error("Failed to get collection stats: %s", exc)
            return {
                "count": 0,
                "name": self._settings.COLLECTION_NAME,
                "status": f"error: {exc}",
            }

    def delete_collection(self) -> None:
        """Delete the entire collection from ChromaDB.

        After deletion, the wrapper re-creates an empty collection so
        that subsequent operations do not fail.

        Raises:
            RuntimeError: If the deletion fails.
        """
        try:
            self._client.delete_collection(self._settings.COLLECTION_NAME)
            # Re-create so the instance remains usable
            self._collection = self._client.get_or_create_collection(
                name=self._settings.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "Collection '%s' deleted and re-created",
                self._settings.COLLECTION_NAME,
            )
        except Exception as exc:
            logger.error("Failed to delete collection: %s", exc)
            raise RuntimeError(
                f"Collection deletion failed: {exc}"
            ) from exc
