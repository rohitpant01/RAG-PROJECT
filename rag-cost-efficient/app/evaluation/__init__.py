"""
Evaluation package for the RAG application.

Provides tools for systematic evaluation of retrieval quality, answer accuracy,
and latency performance. Includes a curated evaluation dataset, retrieval and
answer-quality metrics, and an automated evaluation runner with CSV export and
matplotlib visualisation.
"""

from app.evaluation.dataset import EvaluationDataset
from app.evaluation.metrics import (
    compute_latency_stats,
    faithfulness_score,
    groundedness_score,
    hit_rate,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    relevance_score,
)
from app.evaluation.runner import EvaluationRunner

__all__ = [
    "EvaluationDataset",
    "EvaluationRunner",
    "recall_at_k",
    "precision_at_k",
    "hit_rate",
    "mrr",
    "ndcg_at_k",
    "faithfulness_score",
    "relevance_score",
    "groundedness_score",
    "compute_latency_stats",
]
