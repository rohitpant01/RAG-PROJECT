"""
FastAPI dependency injection providers.

Manages singleton instances of configuration, embeddings, vector store,
retriever, LLM provider, RAG chain, and ingestion pipeline via ``@lru_cache``.
"""

from functools import lru_cache
import logging

from app.config.settings import Settings
from app.ingestion.pipeline import IngestionPipeline
from app.llm.chain import RAGChain
from app.llm.provider import BaseLLMProvider, LLMProviderFactory
from app.retrieval.embeddings import SentenceTransformerEmbeddings
from app.retrieval.retriever import RetrieverService
from app.retrieval.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings singleton.

    Returns:
        Settings: Pydantic settings loaded from environment.
    """
    return Settings()


@lru_cache()
def get_embedding_function() -> SentenceTransformerEmbeddings:
    """Return cached embedding wrapper instance.

    Returns:
        SentenceTransformerEmbeddings: SentenceTransformers embedding wrapper.
    """
    settings = get_settings()
    return SentenceTransformerEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        device="cpu",  # Low-cost default
    )


@lru_cache()
def get_vector_store() -> ChromaVectorStore:
    """Return cached ChromaDB vector store wrapper instance.

    Returns:
        ChromaVectorStore: Persistent ChromaDB collection wrapper.
    """
    settings = get_settings()
    embedder = get_embedding_function()
    return ChromaVectorStore(settings=settings, embedding_function=embedder)


@lru_cache()
def get_retriever() -> RetrieverService:
    """Return cached retriever service instance.

    Returns:
        RetrieverService: Top-K similarity search service.
    """
    settings = get_settings()
    vector_store = get_vector_store()
    embedder = get_embedding_function()
    return RetrieverService(
        vector_store=vector_store,
        embedding_function=embedder,
        settings=settings,
    )


@lru_cache()
def get_llm_provider() -> BaseLLMProvider:
    """Return cached LLM provider instance based on active configuration.

    Returns:
        BaseLLMProvider: Configured LLM provider (Gemini or OpenAI).
    """
    settings = get_settings()
    return LLMProviderFactory.create(settings)


@lru_cache()
def get_rag_chain() -> RAGChain:
    """Return cached RAG chain instance orchestrating QA flow.

    Returns:
        RAGChain: Orchestrator instance.
    """
    settings = get_settings()
    retriever = get_retriever()
    llm = get_llm_provider()
    return RAGChain(retriever=retriever, llm_provider=llm, settings=settings)


@lru_cache()
def get_ingestion_pipeline() -> IngestionPipeline:
    """Return cached ingestion pipeline instance.

    Returns:
        IngestionPipeline: Document ingestion and deduplication pipeline.
    """
    settings = get_settings()
    vector_store = get_vector_store()
    embedder = get_embedding_function()
    return IngestionPipeline(
        settings=settings,
        vector_store=vector_store,
        embeddings=embedder,
    )
