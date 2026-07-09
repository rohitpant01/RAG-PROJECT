"""
Shared pytest fixtures for the RAG application test suite.

Provides temporary directories, sample file paths, mock providers,
and pre-configured settings for isolated, reproducible tests.
"""

import os
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Ensure test settings override real environment & disable TF/Flax
# ---------------------------------------------------------------------------
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CHROMA_PERSIST_DIR", "test_chroma_tmp")
os.environ.setdefault("LLM_PROVIDER", "gemini")
os.environ.setdefault("LOG_LEVEL", "DEBUG")


from app.config.settings import Settings  # noqa: E402


# ---------------------------------------------------------------------------
# Directory fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_chroma_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for ChromaDB test storage.

    Yields:
        Path to the temporary ChromaDB directory.
    """
    chroma_dir = tmp_path / "chroma_test"
    chroma_dir.mkdir()
    return chroma_dir


@pytest.fixture()
def tmp_output_dir(tmp_path: Path) -> Path:
    """Create a temporary output directory for evaluation results.

    Yields:
        Path to the temporary output directory.
    """
    out = tmp_path / "eval_output"
    out.mkdir()
    return out


# ---------------------------------------------------------------------------
# Sample file fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_pdf_path(tmp_path: Path) -> Path:
    """Create a minimal sample PDF file for loader testing.

    The PDF contains a single page with the text 'Hello PDF World'.
    Falls back to creating a text file with .pdf extension if the
    ``fpdf2`` library is unavailable (the loader should handle this).

    Returns:
        Path to the sample PDF file.
    """
    pdf_path = tmp_path / "sample.pdf"
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(200, 10, text="Hello PDF World", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(200, 10, text="This is a test PDF document for the RAG system.", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(200, 10, text="It contains sample content for loader testing.", new_x="LMARGIN", new_y="NEXT")
        pdf.output(str(pdf_path))
    except ImportError:
        # Minimal valid PDF (text-only)
        pdf_path.write_text(
            "%PDF-1.0\n1 0 obj<</Pages 2 0 R>>endobj\n"
            "2 0 obj<</Kids[3 0 R]/Count 1>>endobj\n"
            "3 0 obj<</MediaBox[0 0 612 792]>>endobj\n"
            "trailer<</Root 1 0 R>>\n%%EOF\n"
        )
    return pdf_path


@pytest.fixture()
def sample_md_path(tmp_path: Path) -> Path:
    """Create a sample Markdown file for loader testing.

    Returns:
        Path to the sample Markdown file.
    """
    md_path = tmp_path / "sample.md"
    md_path.write_text(
        "# Python Best Practices\n\n"
        "Python is a versatile programming language widely used in "
        "web development, data science, and automation.\n\n"
        "## Virtual Environments\n\n"
        "Always use virtual environments to isolate project dependencies. "
        "Tools like `venv` and `virtualenv` create self-contained "
        "directories with their own Python interpreter.\n\n"
        "## Type Hints\n\n"
        "Type hints improve code readability and enable static analysis. "
        "Use `mypy` to check type annotations at build time.\n\n"
        "## Testing\n\n"
        "Write tests using pytest with fixtures and parametrize. "
        "Aim for high coverage on business-critical paths.\n",
        encoding="utf-8",
    )
    return md_path


@pytest.fixture()
def sample_html_path(tmp_path: Path) -> Path:
    """Create a sample HTML file for loader testing.

    Returns:
        Path to the sample HTML file.
    """
    html_path = tmp_path / "sample.html"
    html_path.write_text(
        "<!DOCTYPE html>\n<html><head><title>Cloud Computing</title></head>\n"
        "<body>\n<h1>Cloud Computing Overview</h1>\n"
        "<p>Cloud computing delivers computing services over the internet, "
        "including servers, storage, databases, networking, and software.</p>\n"
        "<h2>Service Models</h2>\n"
        "<p>IaaS provides virtualised hardware. PaaS adds managed runtimes. "
        "SaaS delivers complete applications.</p>\n"
        "<h2>Auto-Scaling</h2>\n"
        "<p>Auto-scaling adjusts compute resources based on demand, "
        "enabling cost efficiency and consistent performance.</p>\n"
        "</body></html>\n",
        encoding="utf-8",
    )
    return html_path


@pytest.fixture()
def sample_txt_path(tmp_path: Path) -> Path:
    """Create a sample plain text file for loader testing.

    Returns:
        Path to the sample text file.
    """
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text(
        "Machine learning is a subset of artificial intelligence that "
        "enables systems to learn from data and improve from experience "
        "without being explicitly programmed.\n\n"
        "Embeddings are dense vector representations of data that capture "
        "semantic relationships in a continuous vector space.\n",
        encoding="utf-8",
    )
    return txt_path


# ---------------------------------------------------------------------------
# Settings fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def test_settings(tmp_chroma_dir: Path) -> Settings:
    """Return a ``Settings`` instance configured for testing.

    Uses a temporary ChromaDB directory and disables API keys.

    Returns:
        A ``Settings`` object safe for unit testing.
    """
    return Settings(
        CHROMA_PERSIST_DIR=str(tmp_chroma_dir),
        COLLECTION_NAME="test_collection",
        CHUNK_SIZE=200,
        CHUNK_OVERLAP=50,
        EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
        EMBEDDING_DIMENSION=384,
        TOP_K=3,
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="test-key-not-real",
        OPENAI_API_KEY=None,
        TEMPERATURE=0.0,
        MAX_TOKENS=512,
        LOG_LEVEL="DEBUG",
    )


# ---------------------------------------------------------------------------
# Mock LLM provider
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_llm_provider() -> MagicMock:
    """Return a mock LLM provider that echoes a deterministic response.

    The mock's ``generate`` method returns a simple string by default.
    Tests can override ``return_value`` or ``side_effect`` as needed.

    Returns:
        A ``MagicMock`` mimicking an LLM provider.
    """
    provider = MagicMock()
    provider.generate.return_value = (
        "This is a test answer generated by the mock LLM provider."
    )
    provider.model_name = "mock-model"
    return provider


# ---------------------------------------------------------------------------
# Mock retriever
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_retriever() -> MagicMock:
    """Return a mock retriever for evaluation tests.

    Returns a list of chunk dicts with plausible IDs and content.

    Returns:
        A ``MagicMock`` mimicking a retriever service.
    """
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        {
            "chunk_id": "python_venv_001",
            "content": "Virtual environments isolate dependencies.",
            "score": 0.92,
        },
        {
            "chunk_id": "python_types_001",
            "content": "Type hints improve code readability.",
            "score": 0.87,
        },
        {
            "chunk_id": "ml_embed_001",
            "content": "Embeddings capture semantic meaning.",
            "score": 0.81,
        },
    ]
    return retriever
