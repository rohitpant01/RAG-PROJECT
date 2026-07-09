#!/usr/bin/env python3
"""
Run the full RAG evaluation pipeline.

Usage::

    python scripts/run_evaluation.py [--output-dir data/evaluation_results]
                                      [--top-k 5]
                                      [--latency-iterations 3]
                                      [--dataset-path path/to/dataset.json]

This script:
1. Loads (or creates) an evaluation dataset.
2. Initialises the retriever and LLM provider from application settings.
3. Runs retrieval evaluation, answer-quality evaluation, and latency profiling.
4. Saves CSV results and matplotlib plots to the output directory.
5. Prints an aggregated summary to stdout.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Disable TensorFlow and Flax checks in Transformers to prevent protobuf incompatibility crashes
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Ensure the project root is on sys.path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from app.config.settings import get_settings
from app.evaluation.dataset import EvaluationDataset
from app.evaluation.runner import EvaluationRunner
from app.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Run the RAG system evaluation pipeline.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/evaluation_results",
        help="Directory to save evaluation results (default: data/evaluation_results).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per question (default: 5).",
    )
    parser.add_argument(
        "--latency-iterations",
        type=int,
        default=3,
        help="Repetitions for latency profiling (default: 3).",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to a custom evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--save-dataset",
        type=str,
        default=None,
        help="If set, save the (built-in or loaded) dataset to this path and exit.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the evaluation script."""
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    logger.info("=== RAG Evaluation Pipeline ===")

    # Load or build dataset
    if args.dataset_path:
        logger.info("Loading dataset from %s", args.dataset_path)
        dataset = EvaluationDataset.load(args.dataset_path)
    else:
        logger.info("Using built-in evaluation dataset")
        dataset = EvaluationDataset()

    # Optional: save dataset and exit
    if args.save_dataset:
        dataset.save(args.save_dataset)
        logger.info("Dataset saved to %s. Exiting.", args.save_dataset)
        return

    logger.info("Dataset: %r", dataset)

    # Build retriever and LLM provider
    try:
        from app.retrieval.retriever import RetrieverService

        retriever = RetrieverService(settings=settings)
        logger.info("Retriever initialised")
    except Exception:
        logger.exception("Failed to initialise retriever")
        sys.exit(1)

    try:
        from app.llm.provider import LLMProviderFactory

        llm_provider = LLMProviderFactory.create(settings=settings)
        logger.info("LLM provider initialised: %s", settings.LLM_PROVIDER)
    except Exception:
        logger.exception("Failed to initialise LLM provider")
        sys.exit(1)

    # Run evaluation
    runner = EvaluationRunner(
        retriever=retriever,
        llm_provider=llm_provider,
        dataset=dataset,
        output_dir=args.output_dir,
        top_k=args.top_k,
    )
    summary = runner.run_full_evaluation(latency_iterations=args.latency_iterations)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary.model_dump(), indent=2, default=str))
    print("=" * 60)
    print(f"\nResults saved to: {args.output_dir}/")

    logger.info("Evaluation complete")


if __name__ == "__main__":
    main()
