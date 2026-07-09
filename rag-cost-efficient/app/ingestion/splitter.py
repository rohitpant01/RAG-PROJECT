"""
Text splitter for chunking documents.

Wraps LangChain's ``RecursiveCharacterTextSplitter`` and enriches each
resulting chunk with positional metadata (``chunk_index``, ``start_char``,
``end_char``).
"""

import logging
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.loaders import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chunk data class
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A text chunk produced by splitting a ``Document``.

    Attributes:
        content: The chunk text.
        metadata: Combined original document metadata plus chunk-level
                  positional metadata.
    """

    content: str
    metadata: dict = field(default_factory=dict)

    @property
    def page_content(self) -> str:
        """LangChain Document compatibility property."""
        return self.content


# ---------------------------------------------------------------------------
# Splitter
# ---------------------------------------------------------------------------


class TextSplitter:
    """Configurable text splitter backed by LangChain.

    Uses ``RecursiveCharacterTextSplitter`` with sensible separator
    defaults for prose and markdown.

    Args:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between chunks.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100) -> None:
        """Initialise the splitter with size parameters.

        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Overlap between consecutive chunks.

        Raises:
            ValueError: If ``chunk_overlap`` >= ``chunk_size``.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})"
            )

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )
        logger.info(
            "TextSplitter initialised: chunk_size=%d, overlap=%d",
            chunk_size,
            chunk_overlap,
        )

    def split(self, documents: list[Document]) -> list[Chunk]:
        """Split a list of documents into chunks.

        Each chunk inherits the metadata of its parent document and
        is augmented with ``chunk_index``, ``start_char``, and
        ``end_char`` fields.

        Args:
            documents: List of ``Document`` objects to split.

        Returns:
            A flat list of ``Chunk`` objects across all input documents.
        """
        all_chunks: list[Chunk] = []

        for doc in documents:
            if not doc.content.strip():
                logger.debug("Skipping empty document: %s", doc.metadata)
                continue

            text_pieces: list[str] = self._splitter.split_text(doc.content)
            logger.debug(
                "Split document '%s' into %d chunk(s)",
                doc.metadata.get("filename", "unknown"),
                len(text_pieces),
            )

            search_start = 0
            for idx, piece in enumerate(text_pieces):
                # Compute character offsets within the source text
                start_char = doc.content.find(piece, search_start)
                if start_char == -1:
                    # Fallback: if exact match fails (due to whitespace
                    # trimming), use an estimate
                    start_char = search_start
                end_char = start_char + len(piece)
                search_start = start_char + 1  # advance past this match

                chunk_metadata = {
                    **doc.metadata,
                    "chunk_index": idx,
                    "start_char": start_char,
                    "end_char": end_char,
                }
                all_chunks.append(Chunk(content=piece, metadata=chunk_metadata))

        logger.info(
            "Produced %d total chunk(s) from %d document(s)",
            len(all_chunks),
            len(documents),
        )
        return all_chunks


def split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Convenience helper: split a raw text string into ``Chunk`` objects.

    Args:
        text: Raw input text string.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        A list of ``Chunk`` objects.
    """
    if not text:
        return []
    splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    doc = Document(content=text, metadata={"source": "string_input"})
    return splitter.split([doc])
