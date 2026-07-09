"""
Evaluation metrics for RAG system quality assessment.

Three metric families:

1. **Retrieval metrics** – measure how well the retriever surfaces the
   right chunks (recall@k, precision@k, hit-rate, MRR, nDCG@k).
2. **Answer-quality metrics** – use an LLM-as-judge pattern to score
   faithfulness, relevance, and groundedness of generated answers.
3. **Latency metrics** – compute distributional statistics (mean, p50,
   p95, p99, min, max) over a list of latency measurements.
"""

import json
import logging
import math
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ============================================================================
# Retrieval metrics
# ============================================================================


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: Optional[int] = None,
) -> float:
    """Fraction of relevant items found in the top-k retrieved items.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Cut-off rank.  Defaults to ``len(retrieved_ids)``.

    Returns:
        Recall score in [0.0, 1.0].  Returns 0.0 when *relevant_ids* is
        empty (unanswerable questions) or *k* <= 0.
    """
    if not relevant_ids:
        return 0.0
    k = k if k is not None else len(retrieved_ids)
    if k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(top_k & relevant) / len(relevant)


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: Optional[int] = None,
) -> float:
    """Fraction of top-k retrieved items that are relevant.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Cut-off rank.  Defaults to ``len(retrieved_ids)``.

    Returns:
        Precision score in [0.0, 1.0].  Returns 0.0 when *k* is zero.
    """
    k = k if k is not None else len(retrieved_ids)
    if k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(top_k & relevant) / k


def hit_rate(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: Optional[int] = None,
) -> float:
    """Binary indicator: 1.0 if at least one relevant item is in top-k.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Cut-off rank.  Defaults to ``len(retrieved_ids)``.

    Returns:
        1.0 if there is a hit, 0.0 otherwise.
    """
    if not relevant_ids:
        return 0.0
    k = k if k is not None else len(retrieved_ids)
    if k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return 1.0 if top_k & set(relevant_ids) else 0.0


def mrr(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """Mean Reciprocal Rank – reciprocal of the rank of the first relevant item.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.

    Returns:
        MRR score in (0.0, 1.0] or 0.0 if no relevant item is found.
    """
    relevant = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: Optional[int] = None,
) -> float:
    """Normalised Discounted Cumulative Gain at rank k.

    Uses binary relevance: 1 if the retrieved ID is in the relevant set,
    0 otherwise.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Cut-off rank.  Defaults to ``len(retrieved_ids)``.

    Returns:
        nDCG score in [0.0, 1.0].  Returns 0.0 if *relevant_ids* is empty.
    """
    if not relevant_ids:
        return 0.0
    k = k if k is not None else len(retrieved_ids)
    if k <= 0:
        return 0.0
    relevant = set(relevant_ids)

    # DCG
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in relevant:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because rank starts at 1

    # Ideal DCG (all relevant items at the top)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    return dcg / idcg if idcg > 0 else 0.0


# ============================================================================
# Answer-quality metrics (LLM-as-judge)
# ============================================================================


def _call_llm_judge(
    prompt: str,
    llm_provider: Any,
) -> float:
    """Send a scoring prompt to the LLM and parse a numeric score.

    The prompt is expected to instruct the LLM to return a JSON object
    with a ``"score"`` key (float between 0 and 1).

    Args:
        prompt: The full evaluation prompt.
        llm_provider: An object with a ``generate(prompt)`` method that
            returns a string response.

    Returns:
        A float score in [0.0, 1.0].  Falls back to 0.0 on parse failure.
    """
    try:
        response_obj = llm_provider.generate(prompt)
        response = response_obj.text if hasattr(response_obj, "text") else str(response_obj)
        # Try JSON parse first
        try:
            data = json.loads(response)
            if isinstance(data, dict) and "score" in data:
                return float(max(0.0, min(1.0, data["score"])))
        except (json.JSONDecodeError, TypeError):
            pass

        # Fallback: extract first float from the response
        match = re.search(r"(\d+\.?\d*)", response)
        if match:
            raw_score = float(match.group(1))
            # Normalise if the LLM returned a 0-10 or 0-100 scale
            if raw_score > 1.0:
                raw_score = raw_score / (10.0 if raw_score <= 10 else 100.0)
            return float(max(0.0, min(1.0, raw_score)))

        logger.warning("Could not parse LLM judge score from response: %s", response[:200])
        return 0.0
    except Exception:
        logger.exception("LLM judge call failed")
        return 0.0


def faithfulness_score(
    question: str,
    answer: str,
    context: str,
    llm_provider: Any,
) -> float:
    """Score whether the answer is faithful to the retrieved context.

    Uses an LLM to evaluate if every claim in the answer can be
    attributed to the provided context chunks.

    Args:
        question: The original user question.
        answer: The generated answer text.
        context: Concatenated retrieved context chunks.
        llm_provider: An LLM provider with a ``generate`` method.

    Returns:
        A float score in [0.0, 1.0] where 1.0 = perfectly faithful.
    """
    prompt = (
        "You are an evaluation judge.  Given a QUESTION, an ANSWER, and the "
        "CONTEXT used to produce the answer, score the faithfulness of the "
        "answer on a scale from 0.0 to 1.0.\n\n"
        "Faithfulness means every claim in the ANSWER can be directly "
        "supported by information in the CONTEXT.  If the answer contains "
        "claims not in the context, lower the score.\n\n"
        f"QUESTION: {question}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"ANSWER: {answer}\n\n"
        'Respond with ONLY a JSON object: {{"score": <float 0-1>}}'
    )
    return _call_llm_judge(prompt, llm_provider)


def relevance_score(
    question: str,
    answer: str,
    llm_provider: Any,
) -> float:
    """Score whether the answer is relevant to the question.

    Args:
        question: The original user question.
        answer: The generated answer text.
        llm_provider: An LLM provider with a ``generate`` method.

    Returns:
        A float score in [0.0, 1.0] where 1.0 = perfectly relevant.
    """
    prompt = (
        "You are an evaluation judge.  Given a QUESTION and an ANSWER, "
        "score how relevant the answer is to the question on a scale from "
        "0.0 to 1.0.\n\n"
        "A score of 1.0 means the answer directly and completely addresses "
        "the question.  A score of 0.0 means the answer is entirely "
        "off-topic.\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer}\n\n"
        'Respond with ONLY a JSON object: {{"score": <float 0-1>}}'
    )
    return _call_llm_judge(prompt, llm_provider)


def groundedness_score(
    answer: str,
    context: str,
    llm_provider: Any,
) -> float:
    """Score whether the answer is grounded in the provided context.

    Similar to faithfulness but focuses on whether the answer *stays
    within* the context rather than inventing new information.

    Args:
        answer: The generated answer text.
        context: Concatenated retrieved context chunks.
        llm_provider: An LLM provider with a ``generate`` method.

    Returns:
        A float score in [0.0, 1.0] where 1.0 = fully grounded.
    """
    prompt = (
        "You are an evaluation judge.  Given an ANSWER and the CONTEXT "
        "from which it was generated, score the groundedness of the answer "
        "on a scale from 0.0 to 1.0.\n\n"
        "Groundedness means the answer does not introduce information "
        "beyond what is present in the context.  Penalise hallucinated "
        "facts heavily.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"ANSWER: {answer}\n\n"
        'Respond with ONLY a JSON object: {{"score": <float 0-1>}}'
    )
    return _call_llm_judge(prompt, llm_provider)


# ============================================================================
# Latency metrics
# ============================================================================


class LatencyStats(BaseModel):
    """Distributional statistics for a collection of latency measurements.

    Attributes:
        mean_ms: Arithmetic mean in milliseconds.
        p50_ms: 50th percentile (median) in milliseconds.
        p95_ms: 95th percentile in milliseconds.
        p99_ms: 99th percentile in milliseconds.
        min_ms: Minimum latency in milliseconds.
        max_ms: Maximum latency in milliseconds.
        count: Number of measurements.
    """

    mean_ms: float = Field(..., description="Mean latency in ms.")
    p50_ms: float = Field(..., description="Median latency in ms.")
    p95_ms: float = Field(..., description="95th-percentile latency in ms.")
    p99_ms: float = Field(..., description="99th-percentile latency in ms.")
    min_ms: float = Field(..., description="Minimum latency in ms.")
    max_ms: float = Field(..., description="Maximum latency in ms.")
    count: int = Field(..., description="Number of measurements.")


def compute_latency_stats(latencies_ms: list[float]) -> LatencyStats:
    """Compute distributional statistics over a list of latency values.

    Args:
        latencies_ms: List of latency measurements in milliseconds.

    Returns:
        A ``LatencyStats`` model with mean, p50, p95, p99, min, max.

    Raises:
        ValueError: If *latencies_ms* is empty.
    """
    if not latencies_ms:
        raise ValueError("Cannot compute stats on an empty latency list.")

    sorted_vals = sorted(latencies_ms)
    n = len(sorted_vals)
    mean = sum(sorted_vals) / n

    def _percentile(pct: float) -> float:
        """Compute the *pct*-th percentile using linear interpolation."""
        idx = (pct / 100.0) * (n - 1)
        lower = int(math.floor(idx))
        upper = int(math.ceil(idx))
        if lower == upper:
            return sorted_vals[lower]
        frac = idx - lower
        return sorted_vals[lower] * (1 - frac) + sorted_vals[upper] * frac

    return LatencyStats(
        mean_ms=round(mean, 3),
        p50_ms=round(_percentile(50), 3),
        p95_ms=round(_percentile(95), 3),
        p99_ms=round(_percentile(99), 3),
        min_ms=round(sorted_vals[0], 3),
        max_ms=round(sorted_vals[-1], 3),
        count=n,
    )
