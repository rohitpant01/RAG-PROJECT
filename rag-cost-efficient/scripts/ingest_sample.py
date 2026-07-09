#!/usr/bin/env python3
"""
Ingest sample data files into the RAG vector store.

Usage::

    python scripts/ingest_sample.py [--data-dir data/raw]
                                     [--chunk-size 500]
                                     [--chunk-overlap 100]

This script:
1. Scans the data directory for supported file types (.md, .html, .txt, .pdf).
2. Loads each file using the appropriate document loader.
3. Splits the text into chunks with the configured overlap.
4. Ingests chunks into ChromaDB via the ingestion pipeline.
5. Prints a summary of ingested documents and deduplication stats.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Disable TensorFlow and Flax checks in Transformers to prevent protobuf incompatibility crashes
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Ensure the project root is on sys.path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from app.config.settings import get_settings
from app.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

# Supported file extensions
SUPPORTED_EXTENSIONS = {".md", ".html", ".htm", ".txt", ".pdf"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Ingest sample data files into the RAG vector store.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory containing files to ingest (default: data/raw).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override chunk size (default: use settings).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Override chunk overlap (default: use settings).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Override ChromaDB collection name (default: use settings).",
    )
    return parser.parse_args()


def discover_files(data_dir: str) -> list[Path]:
    """Find all supported files in the data directory.

    Args:
        data_dir: Root directory to scan.

    Returns:
        List of paths to supported files.
    """
    root = Path(data_dir)
    if not root.exists():
        logger.error("Data directory does not exist: %s", root)
        return []

    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    logger.info("Discovered %d files in %s", len(files), root)
    return sorted(files)


def main() -> None:
    """Entry point for the ingestion script."""
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    logger.info("=== Sample Data Ingestion ===")

    # Discover files
    files = discover_files(args.data_dir)
    if not files:
        logger.warning("No supported files found in %s", args.data_dir)
        print(f"No supported files found in {args.data_dir}")
        print(f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(0)

    print(f"\nFound {len(files)} files to ingest:")
    for f in files:
        print(f"  • {f}")
    print()

    # Build ingestion pipeline
    try:
        from app.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline(settings=settings)
        logger.info("Ingestion pipeline initialised")
    except Exception:
        logger.exception("Failed to initialise ingestion pipeline")
        sys.exit(1)

    # Ingest each file
    total_chunks = 0
    total_new = 0
    total_skipped = 0
    results: list[dict] = []

    for file_path in files:
        t0 = time.perf_counter()
        try:
            result = pipeline.ingest_file(
                file_path=str(file_path),
                chunk_size=args.chunk_size or settings.CHUNK_SIZE,
                chunk_overlap=args.chunk_overlap or settings.CHUNK_OVERLAP,
            )
            elapsed = (time.perf_counter() - t0) * 1000

            # Handle both dict and Pydantic model responses
            if hasattr(result, "model_dump"):
                r = result.model_dump()
            elif isinstance(result, dict):
                r = result
            else:
                r = {"total_chunks": 0, "new_chunks": 0, "skipped_chunks": 0}

            chunks = r.get("total_chunks", 0)
            new = r.get("new_chunks", 0)
            skipped = r.get("skipped_chunks", 0)
            total_chunks += chunks
            total_new += new
            total_skipped += skipped

            results.append({
                "file": str(file_path.name),
                "total_chunks": chunks,
                "new_chunks": new,
                "skipped_chunks": skipped,
                "time_ms": round(elapsed, 1),
            })

            logger.info(
                "Ingested %s: %d chunks (%d new, %d skipped) in %.1f ms",
                file_path.name, chunks, new, skipped, elapsed,
            )
        except Exception:
            logger.exception("Failed to ingest %s", file_path)
            results.append({
                "file": str(file_path.name),
                "error": "ingestion failed",
            })

    # Print summary
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"{'File':<30} {'Chunks':>8} {'New':>6} {'Skipped':>8} {'Time (ms)':>10}")
    print("-" * 60)
    for r in results:
        if "error" in r:
            print(f"{r['file']:<30} {'ERROR':>8}")
        else:
            print(
                f"{r['file']:<30} {r['total_chunks']:>8} "
                f"{r['new_chunks']:>6} {r['skipped_chunks']:>8} "
                f"{r['time_ms']:>10.1f}"
            )
    print("-" * 60)
    print(
        f"{'TOTAL':<30} {total_chunks:>8} {total_new:>6} "
        f"{total_skipped:>8}"
    )
    print("=" * 60)

    logger.info("Ingestion complete: %d total, %d new, %d skipped",
                total_chunks, total_new, total_skipped)


if __name__ == "__main__":
    main()
