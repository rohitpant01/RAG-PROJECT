"""
FastAPI application entry point and factory.

Creates and configures the production RAG HTTP API with lifespan events,
middleware, routers, and CORS policies.
"""

from contextlib import asynccontextmanager
import logging
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app import __version__
from app.api.dependencies import get_embedding_function, get_settings, get_vector_store
from app.api.middleware import RequestTimingMiddleware
from app.api.routes import router as api_router
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI application lifecycle context manager.

    Handles startup preloading of models and initialization of persistent
    vector store, and graceful cleanup upon shutdown.

    Args:
        app: FastAPI application instance.

    Yields:
        None: Control yielded while application is active.
    """
    settings = get_settings()
    configure_logging(level=settings.LOG_LEVEL)
    logger.info("Starting Cost-Efficient RAG System v%s...", __version__)
    logger.info("Configuration: Provider=%s | Model=%s | Collection=%s",
                settings.LLM_PROVIDER, settings.GEMINI_MODEL if settings.LLM_PROVIDER == "gemini" else settings.OPENAI_MODEL, settings.COLLECTION_NAME)

    # Preload embedding model and verify ChromaDB connection on startup
    try:
        logger.info("Preloading embedding model (%s)...", settings.EMBEDDING_MODEL)
        _ = get_embedding_function()
        logger.info("Initializing vector store at %s...", settings.CHROMA_PERSIST_DIR)
        vector_store = get_vector_store()
        stats = vector_store.get_collection_stats()
        logger.info("Vector store initialized successfully. Current chunk count: %d", stats.get("count", 0))
    except Exception as exc:
        logger.error("Startup initialization warning/error: %s", exc)

    yield

    logger.info("Shutting down RAG API service...")


def create_app() -> FastAPI:
    """Application factory for creating configured FastAPI server.

    Returns:
        FastAPI: Fully configured application instance ready for serving.
    """
    app = FastAPI(
        title="Cost-Efficient RAG API",
        description="Production-grade, cost-efficient Retrieval-Augmented Generation API using ChromaDB and FastAPI.",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Register middleware
    app.add_middleware(RequestTimingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(api_router, tags=["RAG Endpoints"])

    return app


# Create default application instance for uvicorn import
app = create_app()


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level=settings.LOG_LEVEL.lower(),
    )
