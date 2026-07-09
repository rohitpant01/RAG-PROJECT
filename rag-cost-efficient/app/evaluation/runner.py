"""
Evaluation runner for end-to-end RAG system benchmarking.

Orchestrates retrieval evaluation, answer-quality evaluation, and latency
profiling across the full evaluation dataset.  Results are saved to CSV
and visualised as matplotlib charts.
"""

import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.evaluation.dataset import EvaluationDataset, EvaluationQuestion
from app.evaluation.metrics import (
    LatencyStats,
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

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


class RetrievalResult(BaseModel):
    """Retrieval-quality result for a single question.

    Attributes:
        question: The evaluation question text.
        category: Question category.
        recall: Recall@k score.
        precision: Precision@k score.
        hit: Hit-rate (binary).
        mrr_score: Mean Reciprocal Rank score.
        ndcg: nDCG@k score.
        retrieved_ids: IDs actually retrieved.
        relevant_ids: Ground-truth relevant IDs.
        latency_ms: Retrieval wall-clock time in ms.
    """

    question: str
    category: str
    recall: float = 0.0
    precision: float = 0.0
    hit: float = 0.0
    mrr_score: float = 0.0
    ndcg: float = 0.0
    retrieved_ids: list[str] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class AnswerResult(BaseModel):
    """Answer-quality result for a single question.

    Attributes:
        question: The evaluation question text.
        category: Question category.
        answer: The generated answer.
        expected_answer: The reference answer.
        faithfulness: Faithfulness score (0–1).
        relevance: Relevance score (0–1).
        groundedness: Groundedness score (0–1).
        retrieval_ms: Retrieval latency in ms.
        generation_ms: LLM generation latency in ms.
        total_ms: End-to-end latency in ms.
    """

    question: str
    category: str
    answer: str = ""
    expected_answer: str = ""
    faithfulness: float = 0.0
    relevance: float = 0.0
    groundedness: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class EvaluationSummary(BaseModel):
    """Aggregated summary of a full evaluation run.

    Attributes:
        timestamp: ISO-8601 timestamp of the evaluation run.
        total_questions: Number of questions evaluated.
        avg_recall: Mean recall across all questions.
        avg_precision: Mean precision across all questions.
        avg_hit_rate: Mean hit-rate.
        avg_mrr: Mean MRR.
        avg_ndcg: Mean nDCG.
        avg_faithfulness: Mean faithfulness score.
        avg_relevance: Mean relevance score.
        avg_groundedness: Mean groundedness score.
        latency_stats: Distributional latency statistics.
    """

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    total_questions: int = 0
    avg_recall: float = 0.0
    avg_precision: float = 0.0
    avg_hit_rate: float = 0.0
    avg_mrr: float = 0.0
    avg_ndcg: float = 0.0
    avg_faithfulness: float = 0.0
    avg_relevance: float = 0.0
    avg_groundedness: float = 0.0
    latency_stats: Optional[LatencyStats] = None


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class EvaluationRunner:
    """Runs retrieval, answer-quality, and latency evaluations.

    Accepts pluggable retriever and LLM-provider instances so the runner
    is decoupled from concrete implementations.

    Args:
        retriever: Object with a ``retrieve(query, top_k)`` method
            returning a list of dicts with at least ``"chunk_id"`` and
            ``"content"`` keys.
        llm_provider: Object with a ``generate(prompt)`` method.
        dataset: An ``EvaluationDataset`` instance (defaults to built-in).
        output_dir: Directory for CSV files and plots.
        top_k: Number of chunks to retrieve per question.
    """

    def __init__(
        self,
        retriever: Any,
        llm_provider: Any,
        dataset: Optional[EvaluationDataset] = None,
        output_dir: str = "data/evaluation_results",
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.dataset = dataset or EvaluationDataset()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.top_k = top_k

        self._retrieval_results: list[RetrievalResult] = []
        self._answer_results: list[AnswerResult] = []
        logger.info(
            "EvaluationRunner initialised: %d questions, output=%s",
            len(self.dataset),
            self.output_dir,
        )

    # -- Retrieval evaluation -----------------------------------------------

    def run_retrieval_evaluation(self) -> list[RetrievalResult]:
        """Evaluate retrieval quality for every question in the dataset.

        Returns:
            A list of ``RetrievalResult`` objects.
        """
        logger.info("Starting retrieval evaluation (%d questions)", len(self.dataset))
        results: list[RetrievalResult] = []

        for question_obj in self.dataset.get_questions():
            result = self._evaluate_retrieval_single(question_obj)
            results.append(result)

        self._retrieval_results = results
        logger.info("Retrieval evaluation complete")
        return results

    def _evaluate_retrieval_single(
        self, question: EvaluationQuestion
    ) -> RetrievalResult:
        """Evaluate retrieval for a single question.

        Args:
            question: The evaluation question.

        Returns:
            A ``RetrievalResult`` with all retrieval metrics populated.
        """
        t0 = time.perf_counter()
        try:
            raw_results = self.retriever.retrieve(question.question, self.top_k)
            retrieved_ids = [
                r.get("chunk_id", r.get("id", ""))
                for r in (raw_results if raw_results else [])
            ]
        except Exception:
            logger.exception("Retrieval failed for: %s", question.question[:80])
            retrieved_ids = []
        latency = (time.perf_counter() - t0) * 1000.0

        relevant = question.relevant_chunk_ids
        return RetrievalResult(
            question=question.question,
            category=question.category,
            recall=recall_at_k(retrieved_ids, relevant, self.top_k),
            precision=precision_at_k(retrieved_ids, relevant, self.top_k),
            hit=hit_rate(retrieved_ids, relevant, self.top_k),
            mrr_score=mrr(retrieved_ids, relevant),
            ndcg=ndcg_at_k(retrieved_ids, relevant, self.top_k),
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant,
            latency_ms=round(latency, 3),
        )

    # -- Answer evaluation --------------------------------------------------

    def run_answer_evaluation(self) -> list[AnswerResult]:
        """Evaluate answer quality (faithfulness, relevance, groundedness).

        Requires a working LLM provider.  Skips unanswerable questions in
        groundedness/faithfulness scoring.

        Returns:
            A list of ``AnswerResult`` objects.
        """
        logger.info("Starting answer evaluation (%d questions)", len(self.dataset))
        results: list[AnswerResult] = []

        for question_obj in self.dataset.get_questions():
            result = self._evaluate_answer_single(question_obj)
            results.append(result)

        self._answer_results = results
        logger.info("Answer evaluation complete")
        return results

    def _evaluate_answer_single(
        self, question: EvaluationQuestion
    ) -> AnswerResult:
        """Evaluate answer quality for a single question.

        Args:
            question: The evaluation question.

        Returns:
            An ``AnswerResult`` with quality scores populated.
        """
        # Retrieve context
        t_ret = time.perf_counter()
        try:
            raw_results = self.retriever.retrieve(question.question, self.top_k)
            chunks = raw_results if raw_results else []
        except Exception:
            logger.exception("Retrieval failed for answer eval: %s", question.question[:80])
            chunks = []
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        context = "\n\n".join(
            c.get("content", c.get("text", "")) for c in chunks
        )

        # Generate answer
        prompt = (
            f"Based on the following context, answer the question.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question.question}\n\n"
            f"Answer:"
        )
        t_gen = time.perf_counter()
        try:
            raw_answer = self.llm_provider.generate(prompt)
            answer = raw_answer.text if hasattr(raw_answer, "text") else str(raw_answer)
        except Exception:
            logger.exception("Generation failed for: %s", question.question[:80])
            answer = ""
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        # Score
        faith = 0.0
        rel = 0.0
        ground = 0.0
        if answer:
            rel = relevance_score(question.question, answer, self.llm_provider)
            if context and question.category != "unanswerable":
                faith = faithfulness_score(
                    question.question, answer, context, self.llm_provider
                )
                ground = groundedness_score(answer, context, self.llm_provider)

        return AnswerResult(
            question=question.question,
            category=question.category,
            answer=answer,
            expected_answer=question.expected_answer,
            faithfulness=round(faith, 4),
            relevance=round(rel, 4),
            groundedness=round(ground, 4),
            retrieval_ms=round(retrieval_ms, 3),
            generation_ms=round(generation_ms, 3),
            total_ms=round(retrieval_ms + generation_ms, 3),
        )

    # -- Latency evaluation -------------------------------------------------

    def run_latency_evaluation(self, iterations: int = 3) -> LatencyStats:
        """Profile end-to-end latency by querying all questions repeatedly.

        Args:
            iterations: Number of times to repeat the full question set.

        Returns:
            A ``LatencyStats`` summary of all measurements.
        """
        logger.info(
            "Starting latency evaluation (%d questions × %d iterations)",
            len(self.dataset),
            iterations,
        )
        latencies: list[float] = []

        for _ in range(iterations):
            for question_obj in self.dataset.get_questions():
                t0 = time.perf_counter()
                try:
                    self.retriever.retrieve(question_obj.question, self.top_k)
                except Exception:
                    pass
                latencies.append((time.perf_counter() - t0) * 1000.0)

        stats = compute_latency_stats(latencies)
        logger.info("Latency evaluation complete: %s", stats)
        return stats

    # -- Full evaluation run ------------------------------------------------

    def run_full_evaluation(self, latency_iterations: int = 3) -> EvaluationSummary:
        """Run all evaluation phases and produce an aggregated summary.

        Args:
            latency_iterations: Repetitions for latency profiling.

        Returns:
            An ``EvaluationSummary`` with all aggregated metrics.
        """
        logger.info("=== Starting full evaluation ===")

        retrieval_results = self.run_retrieval_evaluation()
        answer_results = self.run_answer_evaluation()
        latency_stats = self.run_latency_evaluation(iterations=latency_iterations)

        # Aggregate retrieval metrics
        n = len(retrieval_results) or 1
        avg_recall = sum(r.recall for r in retrieval_results) / n
        avg_precision = sum(r.precision for r in retrieval_results) / n
        avg_hit = sum(r.hit for r in retrieval_results) / n
        avg_mrr = sum(r.mrr_score for r in retrieval_results) / n
        avg_ndcg = sum(r.ndcg for r in retrieval_results) / n

        # Aggregate answer metrics
        na = len(answer_results) or 1
        avg_faith = sum(r.faithfulness for r in answer_results) / na
        avg_rel = sum(r.relevance for r in answer_results) / na
        avg_ground = sum(r.groundedness for r in answer_results) / na

        summary = EvaluationSummary(
            total_questions=len(retrieval_results),
            avg_recall=round(avg_recall, 4),
            avg_precision=round(avg_precision, 4),
            avg_hit_rate=round(avg_hit, 4),
            avg_mrr=round(avg_mrr, 4),
            avg_ndcg=round(avg_ndcg, 4),
            avg_faithfulness=round(avg_faith, 4),
            avg_relevance=round(avg_rel, 4),
            avg_groundedness=round(avg_ground, 4),
            latency_stats=latency_stats,
        )

        # Persist results
        self._save_retrieval_csv(retrieval_results)
        self._save_answer_csv(answer_results)
        self._save_summary(summary)
        self._generate_plots(retrieval_results, answer_results, latency_stats)

        logger.info("=== Full evaluation complete ===")
        return summary

    # -- CSV persistence ----------------------------------------------------

    def _save_retrieval_csv(self, results: list[RetrievalResult]) -> Path:
        """Save retrieval results to a CSV file.

        Args:
            results: List of retrieval results.

        Returns:
            Path to the written CSV file.
        """
        path = self.output_dir / "retrieval_results.csv"
        fieldnames = [
            "question", "category", "recall", "precision", "hit",
            "mrr_score", "ndcg", "latency_ms",
        ]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: getattr(r, k) for k in fieldnames})
        logger.info("Retrieval results saved to %s", path)
        return path

    def _save_answer_csv(self, results: list[AnswerResult]) -> Path:
        """Save answer-quality results to a CSV file.

        Args:
            results: List of answer results.

        Returns:
            Path to the written CSV file.
        """
        path = self.output_dir / "answer_results.csv"
        fieldnames = [
            "question", "category", "faithfulness", "relevance",
            "groundedness", "retrieval_ms", "generation_ms", "total_ms",
        ]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: getattr(r, k) for k in fieldnames})
        logger.info("Answer results saved to %s", path)
        return path

    def _save_summary(self, summary: EvaluationSummary) -> Path:
        """Save the evaluation summary to a JSON file.

        Args:
            summary: The aggregated summary.

        Returns:
            Path to the written JSON file.
        """
        import json

        path = self.output_dir / "evaluation_summary.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary.model_dump(), fh, indent=2)
        logger.info("Summary saved to %s", path)
        return path

    # -- Visualisation -------------------------------------------------------

    def _generate_plots(
        self,
        retrieval_results: list[RetrievalResult],
        answer_results: list[AnswerResult],
        latency_stats: LatencyStats,
    ) -> None:
        """Generate matplotlib evaluation charts.

        Creates three figures:
        1. Retrieval metrics by category (grouped bar chart).
        2. Answer quality scores by category (grouped bar chart).
        3. Latency distribution (bar chart of percentiles).

        Args:
            retrieval_results: Per-question retrieval results.
            answer_results: Per-question answer results.
            latency_stats: Aggregated latency statistics.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")  # Non-interactive backend
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed – skipping plot generation")
            return

        # -- 1. Retrieval metrics by category --------------------------------
        categories = sorted({r.category for r in retrieval_results})
        metric_names = ["recall", "precision", "hit", "mrr_score", "ndcg"]
        cat_metrics: dict[str, dict[str, float]] = {}
        for cat in categories:
            cat_results = [r for r in retrieval_results if r.category == cat]
            n = len(cat_results) or 1
            cat_metrics[cat] = {
                m: sum(getattr(r, m) for r in cat_results) / n
                for m in metric_names
            }

        fig, ax = plt.subplots(figsize=(10, 6))
        x_pos = range(len(categories))
        width = 0.15
        for i, metric in enumerate(metric_names):
            values = [cat_metrics[c][metric] for c in categories]
            offsets = [x + i * width for x in x_pos]
            ax.bar(offsets, values, width, label=metric)
        ax.set_xticks([x + width * 2 for x in x_pos])
        ax.set_xticklabels(categories)
        ax.set_ylabel("Score")
        ax.set_title("Retrieval Metrics by Category")
        ax.legend()
        ax.set_ylim(0, 1.1)
        fig.tight_layout()
        fig.savefig(self.output_dir / "retrieval_metrics.png", dpi=150)
        plt.close(fig)

        # -- 2. Answer quality by category -----------------------------------
        answer_metrics = ["faithfulness", "relevance", "groundedness"]
        cat_answer: dict[str, dict[str, float]] = {}
        for cat in categories:
            cat_results = [r for r in answer_results if r.category == cat]
            n = len(cat_results) or 1
            cat_answer[cat] = {
                m: sum(getattr(r, m) for r in cat_results) / n
                for m in answer_metrics
            }

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        width2 = 0.25
        for i, metric in enumerate(answer_metrics):
            values = [cat_answer[c][metric] for c in categories]
            offsets = [x + i * width2 for x in x_pos]
            ax2.bar(offsets, values, width2, label=metric)
        ax2.set_xticks([x + width2 for x in x_pos])
        ax2.set_xticklabels(categories)
        ax2.set_ylabel("Score")
        ax2.set_title("Answer Quality by Category")
        ax2.legend()
        ax2.set_ylim(0, 1.1)
        fig2.tight_layout()
        fig2.savefig(self.output_dir / "answer_quality.png", dpi=150)
        plt.close(fig2)

        # -- 3. Latency distribution ----------------------------------------
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        labels = ["min", "p50", "mean", "p95", "p99", "max"]
        values = [
            latency_stats.min_ms,
            latency_stats.p50_ms,
            latency_stats.mean_ms,
            latency_stats.p95_ms,
            latency_stats.p99_ms,
            latency_stats.max_ms,
        ]
        bars = ax3.bar(labels, values, color=[
            "#2ecc71", "#3498db", "#9b59b6", "#e67e22", "#e74c3c", "#c0392b",
        ])
        ax3.set_ylabel("Latency (ms)")
        ax3.set_title(f"Retrieval Latency Distribution (n={latency_stats.count})")
        for bar, val in zip(bars, values):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig3.tight_layout()
        fig3.savefig(self.output_dir / "latency_distribution.png", dpi=150)
        plt.close(fig3)

        logger.info("Plots saved to %s", self.output_dir)
