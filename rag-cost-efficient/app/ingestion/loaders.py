"""
Document loaders for various file formats.

Each loader reads a file from disk and returns a list of ``Document``
objects containing the extracted text and associated metadata.  The
``DocumentLoaderFactory`` dispatches to the correct loader based on
file extension.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core data class
# ---------------------------------------------------------------------------


@dataclass
class Document:
    """A single logical document extracted from a source file.

    Attributes:
        content: The extracted text content.
        metadata: Arbitrary metadata dict (filename, page, etc.).
    """

    content: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLoader(ABC):
    """Abstract base class for all document loaders.

    Subclasses must implement the ``load`` method that reads a file and
    returns a list of ``Document`` objects.
    """

    @abstractmethod
    def load(self, file_path: str) -> list[Document]:
        """Load a file and return extracted documents.

        Args:
            file_path: Absolute or relative path to the source file.

        Returns:
            A list of ``Document`` objects.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed.
        """


# ---------------------------------------------------------------------------
# PDF loader (PyMuPDF / fitz)
# ---------------------------------------------------------------------------


class PDFLoader(BaseLoader):
    """Load PDF files using PyMuPDF (fitz).

    Each page is returned as a separate ``Document`` with ``page``
    metadata set to the 1-based page number.
    """

    def load(self, file_path: str) -> list[Document]:
        """Extract text from every page of a PDF.

        Args:
            file_path: Path to the PDF file.

        Returns:
            One ``Document`` per page containing non-empty text.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            ValueError: If PyMuPDF cannot open the file.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ImportError(
                "PyMuPDF (fitz) is required for PDF loading. "
                "Install it with: pip install PyMuPDF"
            ) from exc

        documents: list[Document] = []
        try:
            with fitz.open(str(path)) as pdf:
                logger.info(
                    "Loading PDF: %s (%d pages)", path.name, len(pdf)
                )
                for page_num, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()
                    if text:
                        documents.append(
                            Document(
                                content=text,
                                metadata={
                                    "filename": path.name,
                                    "page": page_num,
                                    "source": str(path.resolve()),
                                },
                            )
                        )
        except Exception as exc:
            logger.error("Failed to load PDF %s: %s", file_path, exc)
            raise ValueError(f"Cannot parse PDF: {file_path}") from exc

        logger.info("Extracted %d page(s) from %s", len(documents), path.name)
        return documents


# ---------------------------------------------------------------------------
# Markdown loader
# ---------------------------------------------------------------------------


class MarkdownLoader(BaseLoader):
    """Load Markdown (``.md``) files as a single document.

    Attempts UTF-8, then falls back to Latin-1 encoding.
    """

    def load(self, file_path: str) -> list[Document]:
        """Read a Markdown file into a single ``Document``.

        Args:
            file_path: Path to the Markdown file.

        Returns:
            A single-element list with the full file content.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be decoded.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Markdown file not found: {file_path}")

        text: str = ""
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                text = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue

        if not text:
            logger.warning("Empty or unreadable markdown file: %s", file_path)
            return []

        logger.info("Loaded markdown file: %s (%d chars)", path.name, len(text))
        return [
            Document(
                content=text,
                metadata={
                    "filename": path.name,
                    "page": 0,
                    "source": str(path.resolve()),
                },
            )
        ]


# ---------------------------------------------------------------------------
# HTML loader
# ---------------------------------------------------------------------------


class HTMLLoader(BaseLoader):
    """Load HTML files, stripping scripts, styles, and tags.

    Uses BeautifulSoup to extract visible text content.
    """

    def load(self, file_path: str) -> list[Document]:
        """Parse an HTML file and extract visible text.

        Args:
            file_path: Path to the HTML file.

        Returns:
            A single-element list with the cleaned text.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"HTML file not found: {file_path}")

        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:
            raise ImportError(
                "beautifulsoup4 is required for HTML loading. "
                "Install it with: pip install beautifulsoup4"
            ) from exc

        raw_html: str = ""
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                raw_html = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue

        if not raw_html:
            logger.warning("Empty or unreadable HTML file: %s", file_path)
            return []

        try:
            soup = BeautifulSoup(raw_html, "html.parser")
            # Remove script and style elements
            for tag in soup(["script", "style", "noscript", "meta", "link"]):
                tag.decompose()

            text = soup.get_text(separator="\n", strip=True)
        except Exception as exc:
            logger.error("Failed to parse HTML %s: %s", file_path, exc)
            raise ValueError(f"Cannot parse HTML: {file_path}") from exc

        if not text.strip():
            logger.warning("No visible text in HTML file: %s", file_path)
            return []

        logger.info("Loaded HTML file: %s (%d chars)", path.name, len(text))
        return [
            Document(
                content=text,
                metadata={
                    "filename": path.name,
                    "page": 0,
                    "source": str(path.resolve()),
                },
            )
        ]


# ---------------------------------------------------------------------------
# Plain text loader
# ---------------------------------------------------------------------------


class TextLoader(BaseLoader):
    """Load plain text (``.txt``) files as a single document."""

    def load(self, file_path: str) -> list[Document]:
        """Read a plain text file.

        Args:
            file_path: Path to the text file.

        Returns:
            A single-element list with the file contents.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {file_path}")

        text: str = ""
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                text = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue

        if not text:
            logger.warning("Empty or unreadable text file: %s", file_path)
            return []

        logger.info("Loaded text file: %s (%d chars)", path.name, len(text))
        return [
            Document(
                content=text,
                metadata={
                    "filename": path.name,
                    "page": 0,
                    "source": str(path.resolve()),
                },
            )
        ]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

# Extension -> loader class mapping
_LOADER_REGISTRY: dict[str, Type[BaseLoader]] = {
    ".pdf": PDFLoader,
    ".md": MarkdownLoader,
    ".markdown": MarkdownLoader,
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
    ".txt": TextLoader,
    ".text": TextLoader,
}


class DocumentLoaderFactory:
    """Dispatch to the correct ``BaseLoader`` subclass based on file extension."""

    @staticmethod
    def get_loader(file_path: str) -> BaseLoader:
        """Return the appropriate loader for the given file.

        Args:
            file_path: Path to the file (only the extension matters).

        Returns:
            An instance of the matching ``BaseLoader`` subclass.

        Raises:
            ValueError: If the file extension is not supported.
        """
        ext = Path(file_path).suffix.lower()
        loader_cls = _LOADER_REGISTRY.get(ext)
        if loader_cls is None:
            supported = ", ".join(sorted(_LOADER_REGISTRY.keys()))
            raise ValueError(
                f"Unsupported file extension '{ext}'. "
                f"Supported extensions: {supported}"
            )
        logger.debug("Selected %s for extension '%s'", loader_cls.__name__, ext)
        return loader_cls()

    @staticmethod
    def supported_extensions() -> list[str]:
        """Return the list of supported file extensions.

        Returns:
            Sorted list of dotted extension strings.
        """
        return sorted(_LOADER_REGISTRY.keys())


def load_document(file_path: str) -> str:
    """Convenience helper: load a file and return its concatenated text content.

    Args:
        file_path: Path to the document file.

    Returns:
        Combined text of all document sections (e.g., pages).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension or content cannot be parsed.
    """
    loader = DocumentLoaderFactory.get_loader(file_path)
    docs = loader.load(file_path)
    return "\n\n".join(doc.content for doc in docs if doc.content)
