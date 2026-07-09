"""
FastAPI HTTP endpoints for the RAG service.

Provides:
- ``POST /ingest``: Ingest PDF, Markdown, or HTML documents or directories.
- ``POST /query``: Execute grounded RAG QA over ingested documents.
- ``GET /health``: Check service health and vector store readiness.
- ``GET /metrics``: Retrieve aggregated latency and token statistics.
"""

import logging
import os
import shutil
import tempfile
from typing import Optional
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.dependencies import (
    get_ingestion_pipeline,
    get_rag_chain,
    get_settings,
    get_vector_store,
)
from app.config.settings import Settings
from app.ingestion.pipeline import IngestionPipeline
from app.llm.chain import RAGChain
from app.models.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
)
from app.retrieval.vector_store import ChromaVectorStore
from app.utils.metrics import MetricsCollector

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/ingest",
    response_model=list[IngestResponse],
    status_code=status.HTTP_200_OK,
    summary="Ingest Documents into Vector Store",
    description="Ingest an uploaded file, a local file path, or an entire directory. Idempotent via SHA-256 deduplication.",
)
async def ingest_documents(
    request: Optional[IngestRequest] = None,
    file: Optional[UploadFile] = File(None),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> list[IngestResponse]:
    """Ingest document(s) into ChromaDB with idempotent SHA-256 deduplication.

    Can be called via multi-part form file upload or JSON body with local file/directory paths.

    Args:
        request: Optional JSON request payload with local file/directory path and chunk settings.
        file: Optional multi-part uploaded file (PDF, MD, HTML).
        pipeline: Injected document ingestion pipeline.

    Returns:
        list[IngestResponse]: List of ingestion result responses for processed documents.

    Raises:
        HTTPException: If no valid file/directory is provided or ingestion fails.
    """
    logger.info("Received ingestion request")
    responses: list[IngestResponse] = []

    # Case 1: Multi-part uploaded file
    if file is not None and file.filename:
        logger.info("Ingesting uploaded file: %s", file.filename)
        # Save to temporary file with correct extension
        ext = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        try:
            chunk_size = request.chunk_size if request else None
            chunk_overlap = request.chunk_overlap if request else None
            result = pipeline.ingest_file(
                file_path=tmp_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            # Override filename in response with original upload name
            result.filename = file.filename
            responses.append(result)
        except Exception as exc:
            logger.error("Failed to ingest uploaded file %s: %s", file.filename, exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Ingestion failed for {file.filename}: {exc}",
            ) from exc
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return responses

    # Case 2: Local file path or directory path via JSON body
    if request is not None:
        if request.file_path:
            if not os.path.exists(request.file_path):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"File not found at path: {request.file_path}",
                )
            try:
                result = pipeline.ingest_file(
                    file_path=request.file_path,
                    chunk_size=request.chunk_size,
                    chunk_overlap=request.chunk_overlap,
                )
                responses.append(result)
            except Exception as exc:
                logger.error("Failed to ingest file %s: %s", request.file_path, exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Ingestion failed for {request.file_path}: {exc}",
                ) from exc
            return responses

        if request.directory_path:
            if not os.path.exists(request.directory_path):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Directory not found at path: {request.directory_path}",
                )
            try:
                results = pipeline.ingest_directory(
                    dir_path=request.directory_path,
                    chunk_size=request.chunk_size,
                    chunk_overlap=request.chunk_overlap,
                )
                responses.extend(results)
            except Exception as exc:
                logger.error("Failed to ingest directory %s: %s", request.directory_path, exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Directory ingestion failed for {request.directory_path}: {exc}",
                ) from exc
            return responses

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Must provide either an uploaded file, or a file_path/directory_path in the JSON request body.",
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query Knowledge Base",
    description="Retrieve relevant document chunks and generate a grounded answer with citations.",
)
async def query_knowledge_base(
    request: QueryRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> QueryResponse:
    """Execute top-K semantic search and grounded LLM answer generation.

    Args:
        request: Query request payload with question, optional top_k, and optional metadata filters.
        rag_chain: Injected RAG orchestrator chain.

    Returns:
        QueryResponse: Structured response containing grounded answer, citations, and latency breakdown.

    Raises:
        HTTPException: If query processing or generation fails.
    """
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    try:
        response = rag_chain.query(
            question=request.question,
            top_k=request.top_k,
            filters=request.filter_metadata,
        )
        return response
    except Exception as exc:
        logger.error("Query processing failed for '%s': %s", request.question, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query execution failed: {exc}",
        ) from exc


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service Health Check",
    description="Check API status, ChromaDB connection state, and total indexed vector count.",
)
async def check_health(
    settings: Settings = Depends(get_settings),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Check API readiness and ChromaDB storage state.

    Args:
        settings: Application settings.
        vector_store: Injected vector store wrapper.

    Returns:
        HealthResponse: Service health indicators and collection statistics.
    """
    try:
        stats = vector_store.get_collection_stats()
        collection_count = stats.get("count", 0)
        chroma_status = "healthy"
        overall_status = "ok"
    except Exception as exc:
        logger.error("Health check vector store probe failed: %s", exc)
        collection_count = 0
        chroma_status = f"degraded: {exc}"
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        chroma_status=chroma_status,
        collection_count=collection_count,
        embedding_model=settings.EMBEDDING_MODEL,
    )


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get System Metrics",
    description="Retrieve aggregated performance, latency, and token consumption statistics.",
)
async def get_metrics() -> MetricsResponse:
    """Retrieve system performance metrics collected across API invocations.

    Returns:
        MetricsResponse: Aggregated query/ingestion stats and average latencies.
    """
    collector = MetricsCollector()
    return collector.get_metrics()
