"""
Sentence-transformer embedding wrapper for the RAG application.

Provides a LangChain-compatible ``Embeddings`` interface backed by
a locally-loaded SentenceTransformers model.  Uses a singleton pattern
to avoid reloading the model on every request.
"""

import logging
import os
import threading
import time
from typing import Any, Optional

from langchain_core.embeddings import Embeddings

# Disable TensorFlow and Flax checks in Transformers to prevent protobuf/TF conflicts
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible embeddings using SentenceTransformers.

    The underlying model is lazily loaded on first use and cached for
    the lifetime of the process (singleton).

    Args:
        model_name: HuggingFace model identifier
                    (e.g. ``sentence-transformers/all-MiniLM-L6-v2``).
        device: Optional computation device (e.g., 'cpu', 'cuda').
    """

    _instance: Optional["SentenceTransformerEmbeddings"] = None
    _singleton_lock: threading.Lock = threading.Lock()

    def __new__(
        cls,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> "SentenceTransformerEmbeddings":
        """Ensure only one instance is created per process.

        Args:
            model_name: HuggingFace model identifier.
            device: Optional computation device.

        Returns:
            The singleton embedding instance.
        """
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._model_loaded = False
                    cls._instance = instance
        return cls._instance

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Store the model name and device; actual loading is deferred.

        Args:
            model_name: HuggingFace model identifier.
            device: Optional computation device.
        """
        if self._model_loaded:
            return
        self._model_name = model_name
        self._device = device
        self._model = None
        self._load_lock = threading.Lock()
        logger.info(
            "SentenceTransformerEmbeddings created (model=%s, device=%s, lazy-load)",
            model_name,
            device,
        )

    def _ensure_model(self) -> None:
        """Lazily load the SentenceTransformer model (thread-safe).

        Raises:
            ImportError: If ``sentence-transformers`` is not installed.
            RuntimeError: If the model fails to load.
        """
        if self._model is not None:
            return

        with self._load_lock:
            # Double-checked locking
            if self._model is not None:
                return

            try:
                os.environ["USE_TF"] = "0"
                os.environ["USE_FLAX"] = "0"
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required. "
                    "Install with: pip install sentence-transformers"
                ) from exc

            logger.info("Loading embedding model: %s (device=%s) …", self._model_name, self._device)
            start = time.perf_counter()
            try:
                if self._device:
                    self._model = SentenceTransformer(self._model_name, device=self._device)
                else:
                    self._model = SentenceTransformer(self._model_name)
            except Exception as exc:
                logger.error(
                    "Failed to load model %s: %s",
                    self._model_name,
                    exc,
                )
                raise RuntimeError(
                    f"Could not load embedding model: {self._model_name}"
                ) from exc

            elapsed = time.perf_counter() - start
            self._model_loaded = True
            logger.info(
                "Embedding model loaded in %.2fs: %s",
                elapsed,
                self._model_name,
            )

    # ------------------------------------------------------------------ #
    # LangChain Embeddings interface
    # ------------------------------------------------------------------ #

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts.

        Args:
            texts: The texts to embed.

        Returns:
            A list of embedding vectors (one per text).
        """
        self._ensure_model()
        logger.debug("Embedding %d document(s)", len(texts))
        start = time.perf_counter()
        vectors = self._model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            "Embedded %d document(s) in %.1fms", len(texts), elapsed_ms
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string.

        Args:
            text: The query text to embed.

        Returns:
            The embedding vector as a list of floats.
        """
        self._ensure_model()
        logger.debug("Embedding query: %.50s…", text)
        start = time.perf_counter()
        vector = self._model.encode(
            [text],
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.debug("Query embedded in %.1fms", elapsed_ms)
        return vector[0].tolist()
