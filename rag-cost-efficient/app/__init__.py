"""
RAG Cost-Efficient Application Package.

A production-quality Retrieval-Augmented Generation system built with
FastAPI, ChromaDB, SentenceTransformers, and Gemini/OpenAI LLM providers.
Designed for cost efficiency with local embeddings and content deduplication.
"""

import os
import warnings

# Disable TensorFlow and Flax checks in Transformers to prevent protobuf incompatibility crashes
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Silence noisy third-party pkg_resources deprecation warnings from Google SDKs
warnings.filterwarnings(
    "ignore", category=UserWarning, message=".*pkg_resources is deprecated.*"
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=".*pkg_resources.declare_namespace.*",
)

__version__ = "1.0.0"
