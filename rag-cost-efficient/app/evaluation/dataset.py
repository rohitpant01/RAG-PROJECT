"""
Evaluation dataset management for RAG system testing.

Provides a curated set of 20 evaluation questions across four categories
(factual, analytical, comparison, unanswerable) covering AI/ML, Python,
and cloud computing topics.  The dataset can be serialised to / loaded
from a JSON file for reproducible evaluation runs.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class EvaluationQuestion(BaseModel):
    """A single evaluation question with ground-truth metadata.

    Attributes:
        question: The natural-language question text.
        expected_answer: The reference answer used for scoring.
        relevant_chunk_ids: Chunk IDs that should be retrieved.
        category: One of 'factual', 'analytical', 'comparison', 'unanswerable'.
    """

    question: str = Field(..., description="Natural-language question text.")
    expected_answer: str = Field(..., description="Reference answer for scoring.")
    relevant_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk IDs expected in the retrieval results.",
    )
    category: str = Field(
        ...,
        description="Question category: factual | analytical | comparison | unanswerable.",
    )


# ---------------------------------------------------------------------------
# Built-in evaluation questions (20 total)
# ---------------------------------------------------------------------------

_DEFAULT_QUESTIONS: list[dict] = [
    # --- Factual (8 questions) ---
    {
        "question": "What is the purpose of virtual environments in Python?",
        "expected_answer": (
            "Virtual environments isolate project dependencies so that "
            "different projects can use different package versions without "
            "conflict.  Tools like venv and virtualenv create lightweight, "
            "self-contained directory trees containing a Python interpreter "
            "and installed packages."
        ),
        "relevant_chunk_ids": [
            "173588570673b2e3113984e5cee02275b517961410d8fcdba0ef9fdb613de080",
            "2266974531ee5f83987e8275ae75c5a205c004e10615e1d3a96d5771f5f2597a",
            "bc87b32f701b3b42dc0a2abcfb9173313e20ae141795c735ef2bae7e0fd1d499",
        ],
        "category": "factual",
    },
    {
        "question": "What are Python type hints and why are they useful?",
        "expected_answer": (
            "Type hints are optional annotations in Python (PEP 484) that "
            "specify expected types for variables, function parameters, and "
            "return values.  They improve code readability, enable static "
            "analysis with tools like mypy, and enhance IDE autocompletion."
        ),
        "relevant_chunk_ids": [
            "1412edb642df7a3ee362490d7f55882b53b45ad800870c54013d51a5f01cefba",
            "7de38beda0975b6bf05ff1bbdbec4a2bca33bea77e4996b7cdbf49a60fee911d",
            "9c5845c33f5f8f06c0c76fee56d813669f8761840a83b7bf18ddb540fd8cddf0",
        ],
        "category": "factual",
    },
    {
        "question": "What is a word embedding in machine learning?",
        "expected_answer": (
            "A word embedding is a dense, low-dimensional vector representation "
            "of a word learned from large text corpora.  Popular techniques "
            "include Word2Vec, GloVe, and FastText.  Embeddings capture "
            "semantic relationships so that similar words have similar vectors."
        ),
        "relevant_chunk_ids": [
            "18fde6bab52c81799a10f662834753976ba97ff3ba0d1f940d20e48111b4bc15",
            "0df6861edf76564c86d0d13c9827b4dbd124c5200a2d76834ae7fa7febd120a1",
            "645809fc88b0d0138eff63d96a6c0188b0da90f47b653c7fc7e89a49dfb72506",
        ],
        "category": "factual",
    },
    {
        "question": "What is Retrieval-Augmented Generation (RAG)?",
        "expected_answer": (
            "RAG combines a retrieval component with a generative language "
            "model.  Relevant documents are first retrieved from a knowledge "
            "base using vector similarity search, then passed as context to "
            "the language model which generates a grounded answer."
        ),
        "relevant_chunk_ids": [
            "61159b5eadeabade95b27011ca2c7c71275fc88dd6665fb3dce6d04a2ef185c2",
            "23736cf62d3be0c8404b567ebf804c56f49220f6ad0b2bc8836285a9ea33980b",
            "96d5bab761278cea5f6c1a317ec664282a40659a221b2df02f7ce0260396202b",
        ],
        "category": "factual",
    },
    {
        "question": "What is auto-scaling in cloud computing?",
        "expected_answer": (
            "Auto-scaling automatically adjusts the number of compute "
            "resources based on current demand.  Cloud providers offer "
            "policies based on CPU utilisation, request count, or custom "
            "metrics, enabling cost efficiency and consistent performance."
        ),
        "relevant_chunk_ids": [
            "103c2ff80a1f6ae2a37a371f980529cf96efa0c8f8e2cdb486ed792623d64a14",
            "84d738629bc03f5889772ad3c1185abffc077ebdf3020506d9a6713fa6306c0e",
            "58b977d1e56226cb9eb9768a2de79d775ae9378eea058df93dcff215ec0217d7",
            "9ca80cf8d82dea767c35b31f2f1530e0dd40c5a21e0c5ac80e04a5395978dee0",
        ],
        "category": "factual",
    },
    {
        "question": "What is the difference between IaaS, PaaS, and SaaS?",
        "expected_answer": (
            "IaaS provides virtualised hardware (VMs, storage, networking). "
            "PaaS adds managed runtime environments and middleware so "
            "developers only manage application code.  SaaS delivers fully "
            "managed software applications accessible over the internet."
        ),
        "relevant_chunk_ids": [
            "9920d4ba4c39a9984236f87283187952714bf38b754dcc3c5f04c1825b31c1ab",
            "efce8685fc9270aa48025382b0f39156c417afee76deec0ce7b92ffaf5ec7b16",
            "df79d9889061bb4e3adbc5a06006c269053018e2d8a4816d9976477fba643045",
            "2fc1200c02cf85764142f77eb3b6e3df25abd2fbe55cb177f27cac117d0a1691",
            "a7a4ca6842e701db21b71db2651bd2ffa69e216f6d1cf1b897a6f895807abf62",
            "298904a6ad578f005161c491ffefe5bdd9171c239bea08625f43b3dc1c1a5acd",
            "b9d3628a3b323c88ad9e8161c50868761aafb75b8c8954df881c5619e2d3a99f",
        ],
        "category": "factual",
    },
    {
        "question": "What is gradient descent in machine learning?",
        "expected_answer": (
            "Gradient descent is an iterative optimisation algorithm that "
            "minimises a loss function by computing its gradient and updating "
            "model parameters in the opposite direction of the gradient.  "
            "Variants include stochastic (SGD), mini-batch, and Adam."
        ),
        "relevant_chunk_ids": [
            "741ffa825f301eabf889d7533d4624d6b9cccbbeeb87dc22d75a7d1fa9140a4a",
            "d793b835fd2e7c759a57b1d1796199ca9cd0972b16e8ed997322d68535539cc1",
            "cf6f94660b4b7ba99767f77b1c96856b6a9994250855e846fa9fc4bbcd76865d",
        ],
        "category": "factual",
    },
    {
        "question": "What is the Global Interpreter Lock (GIL) in Python?",
        "expected_answer": (
            "The GIL is a mutex in CPython that allows only one thread to "
            "execute Python bytecode at a time.  It simplifies memory "
            "management but limits CPU-bound multi-threaded performance.  "
            "Workarounds include multiprocessing, C extensions, and sub-interpreters."
        ),
        "relevant_chunk_ids": [
            "9653e5ad8ab0e84e057d6181d454ffdf1879a6e3393e5359d0340647e779dbd8",
            "ee733abba80dfcab2733a5e50cfc2b9539856152a0a65d3abda522c65f3d9022",
            "b247efb2441ae7fa38452f111dff6097be8c57653dfa80c7a06ba75ef6227c2f",
        ],
        "category": "factual",
    },
    # --- Analytical (5 questions) ---
    {
        "question": "Why might a RAG system return irrelevant answers even with correct retrieval?",
        "expected_answer": (
            "Possible causes include: (1) the retrieved chunks are tangentially "
            "related but lack the specific information needed, (2) the prompt "
            "template does not instruct the LLM to stay grounded in the context, "
            "(3) the LLM hallucinates beyond the provided context, or (4) chunk "
            "boundaries split critical information across non-adjacent chunks."
        ),
        "relevant_chunk_ids": [
            "4fef1f9cf8c19da0a9b7c9784146695590f5d56a62d24db41f90781eb54be8d6",
            "065d21452926881b0e64c4e677737c47e2833feae91b2cdff9519c5b3e0df352",
            "23736cf62d3be0c8404b567ebf804c56f49220f6ad0b2bc8836285a9ea33980b",
        ],
        "category": "analytical",
    },
    {
        "question": "How does chunk size affect RAG retrieval quality?",
        "expected_answer": (
            "Smaller chunks improve retrieval precision because each chunk is "
            "more focused, but may lose important context.  Larger chunks retain "
            "more context but risk diluting relevance scores.  Overlap between "
            "chunks helps preserve context at boundaries.  The optimal size "
            "depends on document structure and query type."
        ),
        "relevant_chunk_ids": [
            "f906750f0d7c8964a5f9da790f6acd2faad1c35162d380ccc56fa01091ed7365",
            "23736cf62d3be0c8404b567ebf804c56f49220f6ad0b2bc8836285a9ea33980b",
        ],
        "category": "analytical",
    },
    {
        "question": "What are the trade-offs between local and cloud-hosted embedding models?",
        "expected_answer": (
            "Local models (e.g. sentence-transformers) have zero per-query cost "
            "and full data privacy but require GPU resources and maintenance.  "
            "Cloud models (e.g. OpenAI embeddings) offer higher quality and "
            "simpler deployment but incur per-token costs and add network latency."
        ),
        "relevant_chunk_ids": [
            "90fc277b2d102b6a0611058df741b8fb337423fca81dd17f7b6515490d887789",
            "e8e0e714bcb7a35becfc55e4e6674519f02cf3df6ccf0dd1ec05549b0361387c",
        ],
        "category": "analytical",
    },
    {
        "question": "What factors should you consider when choosing between serverless and container-based deployment?",
        "expected_answer": (
            "Key factors: (1) cold-start tolerance, (2) execution duration limits, "
            "(3) cost predictability vs. pay-per-use savings, (4) state management "
            "requirements, (5) concurrency model, and (6) vendor lock-in risk.  "
            "Serverless suits bursty, short-lived workloads; containers suit "
            "long-running services with predictable traffic."
        ),
        "relevant_chunk_ids": [
            "4a53fcf0a99720dddc42a9649e5adfe35ad810fd4f4d1063f0bad07f26045018",
            "b675f9ad4165a08d116d537d8632c468197f15b01294c827b76c392716024fea",
            "e9b060e35027d9eefc791dab26f857be3a72ef796b76598141c2bab45db312b8",
        ],
        "category": "analytical",
    },
    {
        "question": "How can Python developers mitigate the performance limitations of the GIL?",
        "expected_answer": (
            "Strategies include: multiprocessing for CPU-bound work, asyncio for "
            "I/O-bound work, C/Cython extensions that release the GIL, using "
            "sub-interpreters (PEP 554), or switching to GIL-free interpreters "
            "like the free-threaded build introduced in Python 3.13."
        ),
        "relevant_chunk_ids": [
            "ee733abba80dfcab2733a5e50cfc2b9539856152a0a65d3abda522c65f3d9022",
            "b247efb2441ae7fa38452f111dff6097be8c57653dfa80c7a06ba75ef6227c2f",
            "accf3286e92107ee4b8e1698662d4b0b85449c8ed7963ed7156f24d33005df73",
        ],
        "category": "analytical",
    },
    # --- Comparison (4 questions) ---
    {
        "question": "Compare ChromaDB and Pinecone for vector storage in terms of cost and scalability.",
        "expected_answer": (
            "ChromaDB is open-source, runs locally with zero hosting cost, and "
            "is ideal for prototyping or moderate-scale applications.  Pinecone "
            "is a managed service with higher throughput and built-in replication "
            "but charges per vector and per query.  ChromaDB scales vertically; "
            "Pinecone scales horizontally with managed sharding."
        ),
        "relevant_chunk_ids": [
            "1d95ed268f7ccf50dcba4686cfbedef85a1e51c1ca594082df3a210c23c93bb3",
            "23736cf62d3be0c8404b567ebf804c56f49220f6ad0b2bc8836285a9ea33980b",
        ],
        "category": "comparison",
    },
    {
        "question": "What are the differences between Python's asyncio and threading for I/O-bound tasks?",
        "expected_answer": (
            "asyncio uses a single-threaded event loop with cooperative "
            "multitasking (await), avoiding context-switch overhead and GIL "
            "contention.  Threading uses OS threads with pre-emptive scheduling, "
            "which is simpler for blocking I/O but incurs higher memory overhead "
            "and potential race conditions."
        ),
        "relevant_chunk_ids": [
            "accf3286e92107ee4b8e1698662d4b0b85449c8ed7963ed7156f24d33005df73",
            "ee733abba80dfcab2733a5e50cfc2b9539856152a0a65d3abda522c65f3d9022",
        ],
        "category": "comparison",
    },
    {
        "question": "Compare supervised and unsupervised learning approaches.",
        "expected_answer": (
            "Supervised learning trains on labelled data to learn input-output "
            "mappings (classification, regression).  Unsupervised learning finds "
            "structure in unlabelled data (clustering, dimensionality reduction).  "
            "Supervised methods generally achieve higher accuracy on targeted "
            "tasks but require costly labelled datasets."
        ),
        "relevant_chunk_ids": [
            "92f9b29e4188f1d72072c8affcf8f339b4a55ad55fa24fc58345c0bda91bb224",
            "8f1338a563d162171c99bfbce5092bddb8a6b042ee3b4df488d07ea414a6742e",
        ],
        "category": "comparison",
    },
    {
        "question": "Compare AWS Lambda, Google Cloud Functions, and Azure Functions for serverless compute.",
        "expected_answer": (
            "All three offer event-driven, pay-per-invocation compute.  Lambda "
            "has the richest ecosystem and longest track record.  Cloud Functions "
            "integrates tightly with GCP services and supports HTTP triggers natively.  "
            "Azure Functions offers the best integration with .NET and supports "
            "durable orchestration patterns out of the box."
        ),
        "relevant_chunk_ids": [
            "b675f9ad4165a08d116d537d8632c468197f15b01294c827b76c392716024fea",
            "e9b060e35027d9eefc791dab26f857be3a72ef796b76598141c2bab45db312b8",
        ],
        "category": "comparison",
    },
    # --- Unanswerable (3 questions) ---
    {
        "question": "What will be the dominant programming language in 2030?",
        "expected_answer": (
            "This question is unanswerable from the provided knowledge base.  "
            "The system should indicate that it cannot determine future language "
            "popularity from the available documents."
        ),
        "relevant_chunk_ids": [],
        "category": "unanswerable",
    },
    {
        "question": "What is the exact revenue of OpenAI in the last fiscal quarter?",
        "expected_answer": (
            "This question is unanswerable because the knowledge base does not "
            "contain financial data about OpenAI.  The system should state that "
            "the information is not available in the provided documents."
        ),
        "relevant_chunk_ids": [],
        "category": "unanswerable",
    },
    {
        "question": "Who will win the next Turing Award?",
        "expected_answer": (
            "This question is unanswerable because it requires predicting a "
            "future event.  The system should indicate that the knowledge base "
            "does not contain information about future award recipients."
        ),
        "relevant_chunk_ids": [],
        "category": "unanswerable",
    },
]


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------


class EvaluationDataset:
    """Manages a collection of evaluation questions for RAG benchmarking.

    Supports loading from / saving to JSON, filtering by category, and
    programmatic construction.

    Attributes:
        questions: The list of evaluation questions.
    """

    def __init__(self, questions: Optional[list[EvaluationQuestion]] = None) -> None:
        """Initialise with an optional list of questions.

        Args:
            questions: Pre-built question list.  If ``None``, the 20
                built-in default questions are used.
        """
        if questions is not None:
            self.questions = questions
        else:
            self.questions = [EvaluationQuestion(**q) for q in _DEFAULT_QUESTIONS]
        logger.info("EvaluationDataset initialised with %d questions", len(self.questions))

    # -- Persistence ---------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationDataset":
        """Load an evaluation dataset from a JSON file.

        Args:
            path: Filesystem path to the JSON file.

        Returns:
            A new ``EvaluationDataset`` populated from the file.

        Raises:
            FileNotFoundError: If *path* does not exist.
            json.JSONDecodeError: If the file contains invalid JSON.
        """
        path = Path(path)
        logger.info("Loading evaluation dataset from %s", path)
        with open(path, "r", encoding="utf-8") as fh:
            raw: list[dict] = json.load(fh)
        questions = [EvaluationQuestion(**item) for item in raw]
        return cls(questions=questions)

    def save(self, path: str | Path) -> None:
        """Persist the dataset to a JSON file.

        Args:
            path: Destination file path.  Parent directories are created
                automatically.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [q.model_dump() for q in self.questions]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        logger.info("Saved %d questions to %s", len(self.questions), path)

    # -- Accessors -----------------------------------------------------------

    def get_questions(
        self, category: Optional[str] = None
    ) -> list[EvaluationQuestion]:
        """Return evaluation questions, optionally filtered by category.

        Args:
            category: If provided, only return questions matching this
                category (case-insensitive).

        Returns:
            List of matching ``EvaluationQuestion`` objects.
        """
        if category is None:
            return list(self.questions)
        cat_lower = category.lower()
        return [q for q in self.questions if q.category.lower() == cat_lower]

    def __len__(self) -> int:
        """Return the number of questions in the dataset."""
        return len(self.questions)

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        cats = {}
        for q in self.questions:
            cats[q.category] = cats.get(q.category, 0) + 1
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(cats.items()))
        return f"EvaluationDataset(total={len(self.questions)}, {breakdown})"
