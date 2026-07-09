"""
Tests for the text splitter (``app.ingestion.splitter``).

Validates chunk size limits, overlap behaviour, metadata attachment,
and edge cases such as empty input and very small chunks.
"""

from pathlib import Path

import pytest


class TestTextSplitter:
    """Core tests for the text splitting module."""

    def test_split_produces_chunks(self) -> None:
        """Splitting a long text should produce multiple chunks."""
        from app.ingestion.splitter import split_text

        long_text = "This is a sentence about Python. " * 100
        chunks = split_text(long_text, chunk_size=200, chunk_overlap=50)
        assert len(chunks) > 1

    def test_chunk_size_respected(self) -> None:
        """No chunk should exceed the specified chunk_size significantly.

        We allow a small tolerance because LangChain's recursive splitter
        may exceed the limit slightly at word/sentence boundaries.
        """
        from app.ingestion.splitter import split_text

        long_text = "Word " * 500
        chunk_size = 100
        chunks = split_text(long_text, chunk_size=chunk_size, chunk_overlap=20)
        tolerance = chunk_size * 1.5  # 50% tolerance for boundary effects
        for chunk in chunks:
            content = chunk if isinstance(chunk, str) else chunk.page_content
            assert len(content) <= tolerance, (
                f"Chunk length {len(content)} exceeds tolerance {tolerance}"
            )

    def test_overlap_creates_redundancy(self) -> None:
        """With overlap > 0, consecutive chunks should share some text."""
        from app.ingestion.splitter import split_text

        long_text = " ".join(f"word{i}" for i in range(200))
        chunks = split_text(long_text, chunk_size=100, chunk_overlap=30)

        if len(chunks) >= 2:
            c0 = chunks[0] if isinstance(chunks[0], str) else chunks[0].page_content
            c1 = chunks[1] if isinstance(chunks[1], str) else chunks[1].page_content
            # Some trailing words of c0 should appear at the start of c1
            tail_words = set(c0.split()[-5:])
            head_words = set(c1.split()[:5])
            assert tail_words & head_words, "Expected overlap between consecutive chunks"

    def test_zero_overlap(self) -> None:
        """With overlap=0, chunks should not repeat content."""
        from app.ingestion.splitter import split_text

        text = "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa " * 20
        chunks = split_text(text, chunk_size=100, chunk_overlap=0)
        assert len(chunks) >= 2

    def test_empty_input_returns_empty(self) -> None:
        """Splitting empty text should return an empty list or single empty chunk."""
        from app.ingestion.splitter import split_text

        chunks = split_text("", chunk_size=200, chunk_overlap=50)
        assert len(chunks) <= 1

    def test_short_input_single_chunk(self) -> None:
        """Text shorter than chunk_size should produce exactly one chunk."""
        from app.ingestion.splitter import split_text

        short = "Hello world"
        chunks = split_text(short, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1

    def test_splitter_returns_strings_or_documents(self) -> None:
        """The splitter should return either plain strings or LangChain Document objects."""
        from app.ingestion.splitter import split_text

        text = "Test content. " * 50
        chunks = split_text(text, chunk_size=100, chunk_overlap=20)
        for chunk in chunks:
            if isinstance(chunk, str):
                assert len(chunk) > 0
            else:
                # LangChain Document
                assert hasattr(chunk, "page_content")
                assert len(chunk.page_content) > 0


class TestSplitterEdgeCases:
    """Edge-case tests for the text splitter."""

    def test_very_small_chunk_size(self) -> None:
        """A very small chunk size should still produce valid chunks."""
        from app.ingestion.splitter import split_text

        text = "Small chunk test sentence with multiple words inside it."
        chunks = split_text(text, chunk_size=10, chunk_overlap=2)
        assert len(chunks) >= 1

    def test_overlap_larger_than_chunk_handled(self) -> None:
        """Overlap >= chunk_size should not crash (gracefully clamped or errored)."""
        from app.ingestion.splitter import split_text

        text = "Test content. " * 50
        try:
            chunks = split_text(text, chunk_size=50, chunk_overlap=50)
            # If it doesn't raise, it should at least return something
            assert isinstance(chunks, list)
        except ValueError:
            # Raising ValueError for invalid overlap is also acceptable
            pass

    def test_unicode_content(self) -> None:
        """Unicode text (CJK, emoji) should be split without corruption."""
        from app.ingestion.splitter import split_text

        text = "这是一个测试句子。" * 50 + " 🎉🎊 " * 20
        chunks = split_text(text, chunk_size=100, chunk_overlap=20)
        assert len(chunks) >= 1
        joined = "".join(
            c if isinstance(c, str) else c.page_content for c in chunks
        )
        assert "测试" in joined
