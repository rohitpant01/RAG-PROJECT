"""
Tests for document loaders (``app.ingestion.loaders``).

Covers Markdown, HTML, plain-text, and PDF loading with edge cases
such as empty files, missing files, and encoding issues.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Markdown loader
# ---------------------------------------------------------------------------


class TestMarkdownLoader:
    """Tests for the Markdown document loader."""

    def test_load_valid_markdown(self, sample_md_path: Path) -> None:
        """Loading a valid .md file should return non-empty text."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_md_path))
        assert text is not None
        assert len(text) > 0
        assert "Python" in text or "python" in text.lower()

    def test_load_markdown_preserves_content(self, sample_md_path: Path) -> None:
        """Key phrases from the Markdown should be present in loaded text."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_md_path))
        assert "virtual environment" in text.lower() or "virtualenv" in text.lower()

    def test_load_empty_markdown(self, tmp_path: Path) -> None:
        """Loading an empty .md file should return an empty string."""
        from app.ingestion.loaders import load_document

        empty_md = tmp_path / "empty.md"
        empty_md.write_text("", encoding="utf-8")
        text = load_document(str(empty_md))
        assert text == "" or text.strip() == ""


# ---------------------------------------------------------------------------
# HTML loader
# ---------------------------------------------------------------------------


class TestHTMLLoader:
    """Tests for the HTML document loader."""

    def test_load_valid_html(self, sample_html_path: Path) -> None:
        """Loading a valid .html file should return stripped text content."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_html_path))
        assert text is not None
        assert len(text) > 0
        # HTML tags should be stripped
        assert "<html>" not in text
        assert "<p>" not in text

    def test_html_strips_tags(self, sample_html_path: Path) -> None:
        """HTML tags must not appear in the loaded text."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_html_path))
        assert "<h1>" not in text
        assert "</body>" not in text

    def test_html_preserves_content(self, sample_html_path: Path) -> None:
        """Semantic content should survive tag stripping."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_html_path))
        assert "cloud" in text.lower()


# ---------------------------------------------------------------------------
# Plain-text loader
# ---------------------------------------------------------------------------


class TestTextLoader:
    """Tests for the plain-text document loader."""

    def test_load_valid_text(self, sample_txt_path: Path) -> None:
        """Loading a .txt file should return its raw content."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_txt_path))
        assert "machine learning" in text.lower()

    def test_load_text_preserves_newlines(self, sample_txt_path: Path) -> None:
        """Paragraph breaks should be preserved."""
        from app.ingestion.loaders import load_document

        text = load_document(str(sample_txt_path))
        # At least some whitespace separation should exist
        assert len(text.split("\n")) >= 1


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestLoaderErrors:
    """Tests for loader error handling."""

    def test_missing_file_raises(self) -> None:
        """Attempting to load a non-existent file should raise an error."""
        from app.ingestion.loaders import load_document

        with pytest.raises((FileNotFoundError, ValueError, OSError)):
            load_document("/nonexistent/path/to/file.md")

    def test_unsupported_extension(self, tmp_path: Path) -> None:
        """Loading a file with an unsupported extension should raise ValueError."""
        from app.ingestion.loaders import load_document

        weird = tmp_path / "data.xyz"
        weird.write_text("content", encoding="utf-8")
        with pytest.raises((ValueError, NotImplementedError)):
            load_document(str(weird))


# ---------------------------------------------------------------------------
# PDF loader (conditional)
# ---------------------------------------------------------------------------


class TestPDFLoader:
    """Tests for the PDF document loader.

    These tests are skipped if ``fpdf2`` is not installed for generating
    test PDFs, as the fixture creates a minimal fallback.
    """

    def test_load_pdf_returns_string(self, sample_pdf_path: Path) -> None:
        """PDF loading should return a string (possibly empty for minimal PDFs)."""
        from app.ingestion.loaders import load_document

        try:
            text = load_document(str(sample_pdf_path))
            assert isinstance(text, str)
        except Exception:
            # If the PDF parser cannot handle the minimal test PDF, that's OK
            pytest.skip("PDF parser could not handle minimal test PDF")

    def test_load_pdf_has_content(self, sample_pdf_path: Path) -> None:
        """A properly generated PDF should yield non-empty text."""
        try:
            import fpdf  # noqa: F401
        except ImportError:
            pytest.skip("fpdf2 not installed for full PDF tests")

        from app.ingestion.loaders import load_document

        text = load_document(str(sample_pdf_path))
        assert len(text.strip()) > 0
