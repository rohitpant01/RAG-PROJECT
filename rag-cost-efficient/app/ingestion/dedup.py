"""
Content-hash deduplication for the RAG ingestion pipeline.

Uses SHA-256 hashes to generate deterministic, idempotent identifiers
for both documents (based on file path) and individual chunks (based
on content).  The ``DedupChecker`` compares incoming chunk IDs against
IDs already present in the ChromaDB collection to skip duplicates.
"""

import hashlib
import logging
from pathlib import Path

from app.ingestion.splitter import Chunk

logger = logging.getLogger(__name__)


def generate_chunk_hash(content: str) -> str:
    """Produce a SHA-256 hex digest of the given text content.

    This hash serves as the chunk's unique ID in ChromaDB, guaranteeing
    that identical text always maps to the same ID (idempotent).

    Args:
        content: The raw text content to hash.

    Returns:
        A 64-character lowercase hex string.
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def generate_document_id(file_path: str) -> str:
    """Produce a SHA-256 hex digest of the file's absolute path.

    Args:
        file_path: The path to the source file.

    Returns:
        A 64-character lowercase hex string.
    """
    absolute_path = str(Path(file_path).resolve())
    return hashlib.sha256(absolute_path.encode("utf-8")).hexdigest()


class DedupChecker:
    """Check for and filter out duplicate chunks.

    Compares chunk content-hashes against a set of IDs already stored
    in the vector store.
    """

    def __init__(self, existing_ids: set[str]) -> None:
        """Initialise with the set of known IDs.

        Args:
            existing_ids: Set of chunk IDs already present in the collection.
        """
        self._existing_ids = existing_ids
        logger.info(
            "DedupChecker initialised with %d existing ID(s)",
            len(existing_ids),
        )

    def is_duplicate(self, chunk_id: str) -> bool:
        """Check whether a chunk ID already exists.

        Args:
            chunk_id: The SHA-256 content hash to check.

        Returns:
            ``True`` if the ID is already known, ``False`` otherwise.
        """
        return chunk_id in self._existing_ids

    def filter_new_chunks(
        self, chunks: list[Chunk]
    ) -> tuple[list[Chunk], int]:
        """Partition chunks into new (unseen) and skipped (duplicate).

        Each chunk's content is hashed, and its ``metadata`` is updated
        with the resulting ``chunk_id`` and ``content_hash`` fields.
        Only chunks whose hash-ID does not appear in the existing set
        are returned.

        Args:
            chunks: List of ``Chunk`` objects to filter.

        Returns:
            A tuple of ``(new_chunks, skipped_count)``.
        """
        new_chunks: list[Chunk] = []
        skipped = 0

        for chunk in chunks:
            content_hash = generate_chunk_hash(chunk.content)
            chunk.metadata["chunk_id"] = content_hash
            chunk.metadata["content_hash"] = content_hash

            if self.is_duplicate(content_hash):
                skipped += 1
                logger.debug("Skipping duplicate chunk: %s", content_hash[:12])
            else:
                new_chunks.append(chunk)
                # Add to existing set so intra-batch duplicates are
                # also caught
                self._existing_ids.add(content_hash)

        logger.info(
            "Dedup result: %d new, %d skipped out of %d total",
            len(new_chunks),
            skipped,
            len(chunks),
        )
        return new_chunks, skipped
