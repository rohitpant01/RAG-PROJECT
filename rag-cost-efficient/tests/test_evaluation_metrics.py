"""
Tests for evaluation metrics (``app.evaluation.metrics``).

Covers retrieval metrics (recall, precision, hit-rate, MRR, nDCG),
answer-quality metrics (faithfulness, relevance, groundedness with
a mock LLM judge), and latency statistics computation.
"""

import json
import math
from unittest.mock import MagicMock

import pytest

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


# ============================================================================
# Retrieval metrics
# ============================================================================


class TestRecallAtK:
    """Tests for recall_at_k."""

    def test_perfect_recall(self) -> None:
        """All relevant items retrieved should yield recall = 1.0."""
        assert recall_at_k(["a", "b", "c"], ["a", "b"]) == 1.0

    def test_partial_recall(self) -> None:
        """Only some relevant items found should yield proportional recall."""
        assert recall_at_k(["a", "x", "y"], ["a", "b"]) == 0.5

    def test_zero_recall(self) -> None:
        """No relevant items found should yield recall = 0.0."""
        assert recall_at_k(["x", "y", "z"], ["a", "b"]) == 0.0

    def test_empty_relevant_returns_zero(self) -> None:
        """Empty relevant set (unanswerable) should return 0.0."""
        assert recall_at_k(["a", "b"], []) == 0.0

    def test_with_k_cutoff(self) -> None:
        """Only the top-k items should be considered."""
        assert recall_at_k(["a", "b", "c"], ["c"], k=2) == 0.0
        assert recall_at_k(["a", "b", "c"], ["c"], k=3) == 1.0

    def test_empty_retrieved(self) -> None:
        """Empty retrieved list should yield 0.0."""
        assert recall_at_k([], ["a", "b"]) == 0.0


class TestPrecisionAtK:
    """Tests for precision_at_k."""

    def test_perfect_precision(self) -> None:
        """All retrieved items relevant should yield precision = 1.0."""
        assert precision_at_k(["a", "b"], ["a", "b"]) == 1.0

    def test_half_precision(self) -> None:
        """Half of retrieved items relevant should yield 0.5."""
        assert precision_at_k(["a", "x"], ["a", "b"]) == 0.5

    def test_zero_precision(self) -> None:
        """No relevant items should yield precision = 0.0."""
        assert precision_at_k(["x", "y"], ["a", "b"]) == 0.0

    def test_k_zero_returns_zero(self) -> None:
        """k=0 should return 0.0 (no items considered)."""
        assert precision_at_k(["a"], ["a"], k=0) == 0.0

    def test_with_k_cutoff(self) -> None:
        """Precision should only consider top-k."""
        assert precision_at_k(["a", "b", "x"], ["a", "b"], k=2) == 1.0
        assert precision_at_k(["x", "a", "b"], ["a", "b"], k=1) == 0.0


class TestHitRate:
    """Tests for hit_rate."""

    def test_hit(self) -> None:
        """At least one relevant item found should return 1.0."""
        assert hit_rate(["x", "a", "y"], ["a", "b"]) == 1.0

    def test_miss(self) -> None:
        """No relevant items found should return 0.0."""
        assert hit_rate(["x", "y", "z"], ["a", "b"]) == 0.0

    def test_empty_relevant(self) -> None:
        """No relevant items defined should return 0.0."""
        assert hit_rate(["a", "b"], []) == 0.0

    def test_with_k_cutoff(self) -> None:
        """Hit-rate should respect the k cutoff."""
        assert hit_rate(["x", "a"], ["a"], k=1) == 0.0
        assert hit_rate(["x", "a"], ["a"], k=2) == 1.0


class TestMRR:
    """Tests for mean reciprocal rank."""

    def test_first_position(self) -> None:
        """Relevant item at rank 1 should return 1.0."""
        assert mrr(["a", "b", "c"], ["a"]) == 1.0

    def test_second_position(self) -> None:
        """Relevant item at rank 2 should return 0.5."""
        assert mrr(["x", "a", "c"], ["a"]) == 0.5

    def test_third_position(self) -> None:
        """Relevant item at rank 3 should return ~0.333."""
        assert abs(mrr(["x", "y", "a"], ["a"]) - 1 / 3) < 1e-9

    def test_no_relevant(self) -> None:
        """No relevant items should return 0.0."""
        assert mrr(["x", "y", "z"], ["a"]) == 0.0

    def test_multiple_relevant_returns_first(self) -> None:
        """MRR uses the first relevant item's rank."""
        assert mrr(["x", "a", "b"], ["a", "b"]) == 0.5


class TestNDCG:
    """Tests for normalised discounted cumulative gain."""

    def test_perfect_ranking(self) -> None:
        """Perfect ranking should yield nDCG = 1.0."""
        assert abs(ndcg_at_k(["a", "b"], ["a", "b"]) - 1.0) < 1e-9

    def test_worst_ranking(self) -> None:
        """No relevant items should yield nDCG = 0.0."""
        assert ndcg_at_k(["x", "y"], ["a", "b"]) == 0.0

    def test_empty_relevant(self) -> None:
        """Empty relevant set should yield 0.0."""
        assert ndcg_at_k(["a", "b"], []) == 0.0

    def test_partial_relevance(self) -> None:
        """Partial relevance should yield nDCG between 0 and 1."""
        score = ndcg_at_k(["x", "a"], ["a", "b"], k=2)
        assert 0.0 < score < 1.0

    def test_k_cutoff(self) -> None:
        """nDCG should respect the k cutoff."""
        s1 = ndcg_at_k(["x", "a", "b"], ["a", "b"], k=1)
        s2 = ndcg_at_k(["x", "a", "b"], ["a", "b"], k=3)
        assert s1 <= s2  # More items should allow equal or better score


# ============================================================================
# Answer-quality metrics (LLM-as-judge)
# ============================================================================


class TestFaithfulnessScore:
    """Tests for faithfulness_score with a mock LLM."""

    def test_high_faithfulness(self) -> None:
        """A mock returning high score should yield high faithfulness."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"score": 0.95}'
        score = faithfulness_score(
            "What is X?", "X is a thing.", "X is a thing in the docs.", mock_llm
        )
        assert 0.9 <= score <= 1.0

    def test_low_faithfulness(self) -> None:
        """A mock returning low score should yield low faithfulness."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"score": 0.1}'
        score = faithfulness_score(
            "What is X?", "X is something else.", "X is a thing.", mock_llm
        )
        assert score <= 0.2

    def test_parse_failure_returns_zero(self) -> None:
        """Unparseable LLM output should return 0.0."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "I cannot evaluate this."
        score = faithfulness_score("Q?", "A.", "C.", mock_llm)
        assert score == 0.0

    def test_llm_exception_returns_zero(self) -> None:
        """An exception from the LLM should return 0.0."""
        mock_llm = MagicMock()
        mock_llm.generate.side_effect = RuntimeError("API error")
        score = faithfulness_score("Q?", "A.", "C.", mock_llm)
        assert score == 0.0


class TestRelevanceScore:
    """Tests for relevance_score with a mock LLM."""

    def test_high_relevance(self) -> None:
        """Mock returning 0.9 should yield high relevance."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"score": 0.9}'
        score = relevance_score("What is Python?", "Python is a language.", mock_llm)
        assert score >= 0.8

    def test_numeric_extraction_fallback(self) -> None:
        """Numeric extraction should work when JSON parsing fails."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "The relevance score is 0.75 out of 1."
        score = relevance_score("Q?", "A.", mock_llm)
        assert 0.7 <= score <= 0.8


class TestGroundednessScore:
    """Tests for groundedness_score with a mock LLM."""

    def test_high_groundedness(self) -> None:
        """Mock returning high score should yield high groundedness."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"score": 0.88}'
        score = groundedness_score("The answer text.", "The context text.", mock_llm)
        assert score >= 0.8

    def test_zero_score(self) -> None:
        """Mock returning 0 should yield 0.0."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"score": 0.0}'
        score = groundedness_score("Hallucinated.", "Different context.", mock_llm)
        assert score == 0.0


# ============================================================================
# Latency metrics
# ============================================================================


class TestComputeLatencyStats:
    """Tests for compute_latency_stats."""

    def test_basic_stats(self) -> None:
        """Basic latency list should produce valid stats."""
        latencies = [10.0, 20.0, 30.0, 40.0, 50.0]
        stats = compute_latency_stats(latencies)
        assert stats.count == 5
        assert stats.mean_ms == 30.0
        assert stats.min_ms == 10.0
        assert stats.max_ms == 50.0
        assert stats.p50_ms == 30.0

    def test_single_value(self) -> None:
        """A single measurement should have all stats equal to that value."""
        stats = compute_latency_stats([42.0])
        assert stats.count == 1
        assert stats.mean_ms == 42.0
        assert stats.p50_ms == 42.0
        assert stats.p95_ms == 42.0
        assert stats.min_ms == 42.0
        assert stats.max_ms == 42.0

    def test_empty_raises(self) -> None:
        """Empty list should raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            compute_latency_stats([])

    def test_p95_higher_than_p50(self) -> None:
        """p95 should be >= p50 for a spread-out distribution."""
        latencies = list(range(1, 101))  # 1, 2, ..., 100
        stats = compute_latency_stats([float(x) for x in latencies])
        assert stats.p95_ms >= stats.p50_ms

    def test_returns_latency_stats_model(self) -> None:
        """Return type should be a LatencyStats Pydantic model."""
        stats = compute_latency_stats([1.0, 2.0, 3.0])
        assert isinstance(stats, LatencyStats)

    def test_large_dataset(self) -> None:
        """Stats should work efficiently on large datasets."""
        import random

        random.seed(42)
        latencies = [random.uniform(5, 500) for _ in range(10_000)]
        stats = compute_latency_stats(latencies)
        assert stats.count == 10_000
        assert stats.min_ms >= 5.0
        assert stats.max_ms <= 500.0
        assert stats.p50_ms < stats.p95_ms
