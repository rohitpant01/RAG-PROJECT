"""
Pydantic schemas for the RAG application.

Defines all request/response models, internal metadata structures, and
API contracts.  Every model uses strict validation and ISO-8601 timestamps.
"""

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Internal metadata
# ---------------------------------------------------------------------------


class ChunkMetadata(BaseModel):
    """Metadata attached to every stored text chunk.

    Attributes:
        filename: Original source filename.
        page: Page number within the source document (0 for non-paged formats).
        chunk_id: Unique identifier for this chunk (SHA-256 of content).
        document_id: Identifier for the parent document (SHA-256 of file path).
        content_hash: SHA-256 hex digest of the raw chunk text.
        timestamp: ISO-8601 ingestion timestamp.
        chunk_index: Sequential index of this chunk within its document.
        start_char: Starting character offset in the source text.
        end_char: Ending character offset in the source text.
    """

    filename: str = Field(..., description="Original source filename.")
    page: int = Field(default=0, description="Page number (0 for non-paged).")
    chunk_id: str = Field(..., description="SHA-256 content hash used as ID.")
    document_id: str = Field(..., description="SHA-256 hash of the file path.")
    content_hash: str = Field(..., description="SHA-256 hex digest of chunk text.")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 ingestion timestamp.",
    )
    chunk_index: int = Field(default=0, description="Sequential chunk index.")
    start_char: int = Field(default=0, description="Start character offset.")
    end_char: int = Field(default=0, description="End character offset.")


# ---------------------------------------------------------------------------
# API request models
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    """Request body for the document ingestion endpoint.

    At least one of ``file_path`` or ``directory_path`` must be provided.

    Attributes:
        file_path: Path to a single file to ingest.
        directory_path: Path to a directory of files to ingest.
        chunk_size: Override for the default chunk size (chars).
        chunk_overlap: Override for the default chunk overlap (chars).
    """

    file_path: Optional[str] = Field(
        default=None, description="Path to a single file to ingest."
    )
    directory_path: Optional[str] = Field(
        default=None, description="Path to a directory of files to ingest."
    )
    chunk_size: Optional[int] = Field(
        default=None, description="Override default chunk size."
    )
    chunk_overlap: Optional[int] = Field(
        default=None, description="Override default chunk overlap."
    )


class QueryRequest(BaseModel):
    """Request body for the RAG query endpoint.

    Attributes:
        question: Natural-language question to answer.
        top_k: Number of chunks to retrieve (overrides default).
        filter_metadata: Optional metadata filters for retrieval.
    """

    question: str = Field(..., description="The question to answer.")
    top_k: Optional[int] = Field(
        default=None, description="Number of chunks to retrieve."
    )
    filter_metadata: Optional[dict] = Field(
        default=None, description="Metadata filters for retrieval."
    )


# ---------------------------------------------------------------------------
# API response models
# ---------------------------------------------------------------------------


class IngestResponse(BaseModel):
    """Response returned after ingesting a single document.

    Attributes:
        status: Human-readable status string.
        document_id: SHA-256 document identifier.
        filename: Name of the ingested file.
        total_chunks: Total chunks produced by splitting.
        new_chunks: Chunks actually inserted (not duplicates).
        skipped_chunks: Chunks skipped due to deduplication.
        processing_time_ms: Wall-clock processing time in milliseconds.
    """

    status: str = Field(..., description="Human-readable status string.")
    document_id: str = Field(..., description="SHA-256 document identifier.")
    filename: str = Field(..., description="Name of the ingested file.")
    total_chunks: int = Field(..., description="Total chunks produced.")
    new_chunks: int = Field(..., description="New chunks inserted.")
    skipped_chunks: int = Field(..., description="Chunks skipped (duplicates).")
    processing_time_ms: float = Field(..., description="Processing time in ms.")


class Citation(BaseModel):
    """A single citation linking an answer span to a source chunk.

    Attributes:
        chunk_id: ID of the cited chunk.
        document_id: Parent document identifier.
        filename: Source filename.
        page: Page number in the source.
        content_snippet: Short excerpt from the chunk.
        relevance_score: Similarity score from the vector search.
    """

    chunk_id: str = Field(..., description="ID of the cited chunk.")
    document_id: str = Field(..., description="Parent document identifier.")
    filename: str = Field(..., description="Source filename.")
    page: int = Field(default=0, description="Source page number.")
    content_snippet: str = Field(..., description="Excerpt from the chunk.")
    relevance_score: float = Field(..., description="Vector similarity score.")


class QueryResponse(BaseModel):
    """Response returned for a RAG query.

    Attributes:
        answer: The generated answer text.
        citations: List of citations backing the answer.
        retrieval_time_ms: Time spent on vector retrieval.
        generation_time_ms: Time spent on LLM generation.
        total_time_ms: End-to-end query time.
        tokens_used: Tokens consumed by the LLM.
        chunks_retrieved: Number of chunks retrieved.
        model_used: LLM model identifier.
    """

    answer: str = Field(..., description="Generated answer text.")
    citations: list[Citation] = Field(
        default_factory=list, description="Source citations."
    )
    retrieval_time_ms: float = Field(..., description="Retrieval time in ms.")
    generation_time_ms: float = Field(..., description="Generation time in ms.")
    total_time_ms: float = Field(..., description="Total query time in ms.")
    tokens_used: int = Field(default=0, description="Tokens consumed.")
    chunks_retrieved: int = Field(default=0, description="Chunks retrieved.")
    model_used: str = Field(default="", description="LLM model identifier.")


class HealthResponse(BaseModel):
    """Response for the health-check endpoint.

    Attributes:
        status: Overall health status.
        chroma_status: ChromaDB connectivity status.
        collection_count: Number of documents in the collection.
        embedding_model: Name of the loaded embedding model.
    """

    status: str = Field(..., description="Overall health status.")
    chroma_status: str = Field(..., description="ChromaDB connectivity status.")
    collection_count: int = Field(default=0, description="Documents in collection.")
    embedding_model: str = Field(..., description="Loaded embedding model.")


class QueryStats(BaseModel):
    """Aggregated statistics for a set of queries.

    Attributes:
        total_queries: Number of queries served.
        avg_retrieval_ms: Mean retrieval time in ms.
        avg_generation_ms: Mean generation time in ms.
        avg_total_ms: Mean total time in ms.
        avg_tokens: Mean tokens consumed per query.
        avg_chunks: Mean chunks retrieved per query.
    """

    total_queries: int = Field(default=0, description="Total queries served.")
    avg_retrieval_ms: float = Field(default=0.0, description="Mean retrieval ms.")
    avg_generation_ms: float = Field(default=0.0, description="Mean generation ms.")
    avg_total_ms: float = Field(default=0.0, description="Mean total ms.")
    avg_tokens: float = Field(default=0.0, description="Mean tokens per query.")
    avg_chunks: float = Field(default=0.0, description="Mean chunks per query.")


class IngestionStats(BaseModel):
    """Aggregated statistics for document ingestion.

    Attributes:
        total_ingestions: Number of documents ingested.
        total_chunks_created: Total new chunks stored.
        total_chunks_skipped: Total duplicate chunks skipped.
        avg_processing_ms: Mean processing time per document.
    """

    total_ingestions: int = Field(default=0, description="Documents ingested.")
    total_chunks_created: int = Field(default=0, description="New chunks stored.")
    total_chunks_skipped: int = Field(default=0, description="Duplicate chunks skipped.")
    avg_processing_ms: float = Field(default=0.0, description="Mean processing ms.")


class MetricsResponse(BaseModel):
    """Response for the metrics endpoint.

    Attributes:
        query_stats: Aggregated query performance metrics.
        ingestion_stats: Aggregated ingestion metrics.
        uptime_seconds: Seconds since application start.
    """

    query_stats: QueryStats = Field(
        default_factory=QueryStats, description="Query performance metrics."
    )
    ingestion_stats: IngestionStats = Field(
        default_factory=IngestionStats, description="Ingestion metrics."
    )
    uptime_seconds: float = Field(default=0.0, description="Uptime in seconds.")
