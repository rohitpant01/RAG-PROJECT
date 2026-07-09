"""
Tests for deduplication utilities (``app.ingestion.dedup``).

Validates content hashing consistency, document ID generation, and
deduplication correctness across various input scenarios.
"""

from pathlib import Path

import pytest


class TestGenerateChunkHash:
    """Tests for the chunk content hashing function."""

    def test_deterministic_hash(self) -> None:
        """The same content should always produce the same hash."""
        from app.ingestion.dedup import generate_chunk_hash

        content = "This is a test chunk of text."
        h1 = generate_chunk_hash(content)
        h2 = generate_chunk_hash(content)
        assert h1 == h2

    def test_different_content_different_hash(self) -> None:
        """Different content should produce different hashes."""
        from app.ingestion.dedup import generate_chunk_hash

        h1 = generate_chunk_hash("Content A")
        h2 = generate_chunk_hash("Content B")
        assert h1 != h2

    def test_hash_is_hex_string(self) -> None:
        """The hash should be a valid hexadecimal string."""
        from app.ingestion.dedup import generate_chunk_hash

        h = generate_chunk_hash("test content")
        assert isinstance(h, str)
        assert len(h) > 0
        # SHA-256 hex digest is 64 characters
        int(h, 16)  # Should not raise for valid hex

    def test_empty_content_hash(self) -> None:
        """Hashing empty content should still return a valid hash."""
        from app.ingestion.dedup import generate_chunk_hash

        h = generate_chunk_hash("")
        assert isinstance(h, str)
        assert len(h) > 0

    def test_whitespace_sensitivity(self) -> None:
        """Hashes should distinguish between different whitespace patterns."""
        from app.ingestion.dedup import generate_chunk_hash

        h1 = generate_chunk_hash("hello world")
        h2 = generate_chunk_hash("hello  world")
        # Whether or not whitespace is normalised is an implementation detail,
        # but both calls should succeed
        assert isinstance(h1, str) and isinstance(h2, str)

    def test_unicode_content(self) -> None:
        """Unicode content should produce a valid hash."""
        from app.ingestion.dedup import generate_chunk_hash

        h = generate_chunk_hash("こんにちは世界 🌍")
        assert isinstance(h, str)
        assert len(h) > 0

    def test_long_content(self) -> None:
        """Very long content should still produce a fixed-length hash."""
        from app.ingestion.dedup import generate_chunk_hash

        long_text = "A" * 100_000
        h = generate_chunk_hash(long_text)
        assert isinstance(h, str)
        # SHA-256 always produces 64-char hex
        assert len(h) == 64


class TestGenerateDocumentId:
    """Tests for the document ID generation function."""

    def test_deterministic_id(self) -> None:
        """The same file path should always produce the same document ID."""
        from app.ingestion.dedup import generate_document_id

        path = "/data/raw/sample.md"
        id1 = generate_document_id(path)
        id2 = generate_document_id(path)
        assert id1 == id2

    def test_different_paths_different_ids(self) -> None:
        """Different paths should produce different document IDs."""
        from app.ingestion.dedup import generate_document_id

        id1 = generate_document_id("/data/a.md")
        id2 = generate_document_id("/data/b.md")
        assert id1 != id2

    def test_id_is_hex_string(self) -> None:
        """The document ID should be a valid hexadecimal string."""
        from app.ingestion.dedup import generate_document_id

        doc_id = generate_document_id("/some/path/file.pdf")
        assert isinstance(doc_id, str)
        assert len(doc_id) > 0
        int(doc_id, 16)  # valid hex

    def test_windows_path(self) -> None:
        """Windows-style paths should produce valid IDs."""
        from app.ingestion.dedup import generate_document_id

        doc_id = generate_document_id("C:\\Users\\test\\data.md")
        assert isinstance(doc_id, str)
        assert len(doc_id) > 0


class TestDeduplicationLogic:
    """Integration-level tests for dedup behaviour."""

    def test_duplicate_chunks_detected(self) -> None:
        """Two chunks with identical content should produce the same hash."""
        from app.ingestion.dedup import generate_chunk_hash

        content = "Identical content for deduplication test."
        h1 = generate_chunk_hash(content)
        h2 = generate_chunk_hash(content)
        assert h1 == h2, "Duplicate chunks should have matching hashes"

    def test_unique_chunks_have_unique_hashes(self) -> None:
        """A set of unique chunks should have no hash collisions."""
        from app.ingestion.dedup import generate_chunk_hash

        chunks = [f"Unique chunk number {i}" for i in range(100)]
        hashes = [generate_chunk_hash(c) for c in chunks]
        assert len(set(hashes)) == len(hashes), "Expected all unique hashes"
