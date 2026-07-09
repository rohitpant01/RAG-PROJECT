"""
In-memory metrics collector for the RAG application.

Provides a thread-safe singleton that aggregates query and ingestion
statistics.  Designed for lightweight operational visibility without
requiring an external metrics backend.
"""

import logging
import threading
import time
from typing import Optional

from app.models.schemas import (
    IngestionStats,
    MetricsResponse,
    QueryStats,
)

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Thread-safe singleton that accumulates runtime metrics.

    Uses a ``threading.Lock`` so that concurrent requests can safely
    update counters without data races.

    Usage::

        collector = MetricsCollector()
        collector.record_query(retrieval_ms=12.3, ...)
        metrics = collector.get_metrics()
    """

    _instance: Optional["MetricsCollector"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "MetricsCollector":
        """Ensure only a single instance is ever created.

        Returns:
            The singleton ``MetricsCollector`` instance.
        """
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self) -> None:
        """Initialise counters (runs only once thanks to the guard)."""
        if self._initialized:
            return
        self._data_lock = threading.Lock()
        self._start_time: float = time.time()

        # Query metrics accumulators
        self._total_queries: int = 0
        self._sum_retrieval_ms: float = 0.0
        self._sum_generation_ms: float = 0.0
        self._sum_total_ms: float = 0.0
        self._sum_tokens: int = 0
        self._sum_chunks: int = 0

        # Ingestion metrics accumulators
        self._total_ingestions: int = 0
        self._total_chunks_created: int = 0
        self._total_chunks_skipped: int = 0
        self._sum_processing_ms: float = 0.0

        self._initialized = True
        logger.info("MetricsCollector initialised")

    # ------------------------------------------------------------------ #
    # Recording helpers
    # ------------------------------------------------------------------ #

    def record_query(
        self,
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
        tokens: int,
        chunks: int,
    ) -> None:
        """Record metrics for a single query.

        Args:
            retrieval_ms: Milliseconds spent on vector retrieval.
            generation_ms: Milliseconds spent on LLM generation.
            total_ms: End-to-end milliseconds for the query.
            tokens: Number of tokens consumed.
            chunks: Number of chunks retrieved.
        """
        with self._data_lock:
            self._total_queries += 1
            self._sum_retrieval_ms += retrieval_ms
            self._sum_generation_ms += generation_ms
            self._sum_total_ms += total_ms
            self._sum_tokens += tokens
            self._sum_chunks += chunks
        logger.debug(
            "Recorded query metrics: retrieval=%.1fms generation=%.1fms total=%.1fms",
            retrieval_ms,
            generation_ms,
            total_ms,
        )

    def record_ingestion(
        self,
        document_id: str,
        chunks_total: int,
        chunks_new: int,
        processing_ms: float,
    ) -> None:
        """Record metrics for a single document ingestion.

        Args:
            document_id: Identifier of the ingested document.
            chunks_total: Total chunks produced from the document.
            chunks_new: New (non-duplicate) chunks stored.
            processing_ms: Milliseconds spent processing.
        """
        skipped = chunks_total - chunks_new
        with self._data_lock:
            self._total_ingestions += 1
            self._total_chunks_created += chunks_new
            self._total_chunks_skipped += skipped
            self._sum_processing_ms += processing_ms
        logger.debug(
            "Recorded ingestion metrics: doc=%s new=%d skipped=%d time=%.1fms",
            document_id,
            chunks_new,
            skipped,
            processing_ms,
        )

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #

    def get_metrics(self) -> MetricsResponse:
        """Build and return the current aggregated metrics.

        Returns:
            MetricsResponse: A snapshot of all accumulated metrics.
        """
        with self._data_lock:
            tq = self._total_queries
            ti = self._total_ingestions
            uptime = time.time() - self._start_time

            query_stats = QueryStats(
                total_queries=tq,
                avg_retrieval_ms=(
                    self._sum_retrieval_ms / tq if tq > 0 else 0.0
                ),
                avg_generation_ms=(
                    self._sum_generation_ms / tq if tq > 0 else 0.0
                ),
                avg_total_ms=(
                    self._sum_total_ms / tq if tq > 0 else 0.0
                ),
                avg_tokens=(
                    self._sum_tokens / tq if tq > 0 else 0.0
                ),
                avg_chunks=(
                    self._sum_chunks / tq if tq > 0 else 0.0
                ),
            )

            ingestion_stats = IngestionStats(
                total_ingestions=ti,
                total_chunks_created=self._total_chunks_created,
                total_chunks_skipped=self._total_chunks_skipped,
                avg_processing_ms=(
                    self._sum_processing_ms / ti if ti > 0 else 0.0
                ),
            )

        return MetricsResponse(
            query_stats=query_stats,
            ingestion_stats=ingestion_stats,
            uptime_seconds=round(uptime, 2),
        )

    def reset(self) -> None:
        """Reset all metrics to zero.  Useful for testing.

        Returns:
            None
        """
        with self._data_lock:
            self._total_queries = 0
            self._sum_retrieval_ms = 0.0
            self._sum_generation_ms = 0.0
            self._sum_total_ms = 0.0
            self._sum_tokens = 0
            self._sum_chunks = 0
            self._total_ingestions = 0
            self._total_chunks_created = 0
            self._total_chunks_skipped = 0
            self._sum_processing_ms = 0.0
            self._start_time = time.time()
        logger.info("MetricsCollector reset")
