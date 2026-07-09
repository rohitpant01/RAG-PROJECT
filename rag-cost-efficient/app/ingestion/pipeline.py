"""
Ingestion pipeline orchestrator.

Ties together document loading, text splitting, deduplication, embedding,
and vector storage into a single ``IngestionPipeline`` class.  Supports
both single-file and directory-level ingestion with partial-failure
tolerance.
"""

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config.settings import Settings
from app.ingestion.dedup import DedupChecker, generate_document_id
from app.ingestion.loaders import DocumentLoaderFactory
from app.ingestion.splitter import TextSplitter
from app.models.schemas import IngestResponse
from app.retrieval.embeddings import SentenceTransformerEmbeddings
from app.retrieval.vector_store import ChromaVectorStore
from app.utils.metrics import MetricsCollector

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """End-to-end document ingestion pipeline.

    Orchestrates: **load → split → dedup → embed → store** with
    comprehensive logging and error handling.

    Args:
        settings: Application settings.
        vector_store: The ChromaDB vector store wrapper.
        embeddings: The sentence-transformer embedding function.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: ChromaVectorStore | None = None,
        embeddings: SentenceTransformerEmbeddings | None = None,
    ) -> None:
        """Initialise the pipeline with its dependencies.

        Args:
            settings: Application settings instance (auto-loaded if None).
            vector_store: ChromaDB wrapper for storage (auto-loaded if None).
            embeddings: Embedding function for vectorisation (auto-loaded if None).
        """
        if settings is None:
            from app.config.settings import get_settings
            settings = get_settings()
        self._settings = settings

        if embeddings is None:
            from app.retrieval.embeddings import SentenceTransformerEmbeddings
            embeddings = SentenceTransformerEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                device="cpu",
            )
        self._embeddings = embeddings

        if vector_store is None:
            from app.retrieval.vector_store import ChromaVectorStore
            vector_store = ChromaVectorStore(
                settings=settings,
                embedding_function=embeddings,
            )
        self._vector_store = vector_store

        self._metrics = MetricsCollector()
        logger.info("IngestionPipeline initialised")

    def ingest_file(
        self,
        file_path: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestResponse:
        """Ingest a single file through the full pipeline.

        Args:
            file_path: Path to the file to ingest.
            chunk_size: Override chunk size (uses settings default if None).
            chunk_overlap: Override chunk overlap (uses settings default if None).

        Returns:
            An ``IngestResponse`` with ingestion statistics.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file type is unsupported or parsing fails.
        """
        start = time.perf_counter()
        path = Path(file_path).resolve()
        logger.info("Starting ingestion of file: %s", path)

        # --- 1. Load ---
        loader = DocumentLoaderFactory.get_loader(str(path))
        documents = loader.load(str(path))
        logger.info(
            "Loaded %d document section(s) from %s", len(documents), path.name
        )

        if not documents:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return IngestResponse(
                status="skipped",
                document_id=generate_document_id(str(path)),
                filename=path.name,
                total_chunks=0,
                new_chunks=0,
                skipped_chunks=0,
                processing_time_ms=round(elapsed_ms, 2),
            )

        # --- 2. Split ---
        effective_chunk_size = chunk_size or self._settings.CHUNK_SIZE
        effective_overlap = chunk_overlap or self._settings.CHUNK_OVERLAP
        splitter = TextSplitter(
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_overlap,
        )
        chunks = splitter.split(documents)
        logger.info("Produced %d chunk(s) from %s", len(chunks), path.name)

        # --- 3. Dedup ---
        existing_ids = self._vector_store.get_existing_ids()
        dedup = DedupChecker(existing_ids)
        document_id = generate_document_id(str(path))

        # Enrich chunk metadata with document_id and timestamp
        timestamp = datetime.now(timezone.utc).isoformat()
        for chunk in chunks:
            chunk.metadata["document_id"] = document_id
            chunk.metadata["timestamp"] = timestamp

        new_chunks, skipped_count = dedup.filter_new_chunks(chunks)
        total_chunks = len(chunks)
        logger.info(
            "Dedup for %s: %d new, %d skipped",
            path.name,
            len(new_chunks),
            skipped_count,
        )

        # --- 4. Embed & Store ---
        if new_chunks:
            contents = [c.content for c in new_chunks]
            embeddings_vectors = self._embeddings.embed_documents(contents)

            ids = [c.metadata["chunk_id"] for c in new_chunks]
            metadatas = []
            for c in new_chunks:
                # ChromaDB only accepts str/int/float/bool values
                meta = {}
                for k, v in c.metadata.items():
                    if isinstance(v, (str, int, float, bool)):
                        meta[k] = v
                    else:
                        meta[k] = str(v)
                metadatas.append(meta)

            self._vector_store.add_chunks(
                ids=ids,
                embeddings=embeddings_vectors,
                documents=contents,
                metadatas=metadatas,
            )
            logger.info(
                "Stored %d new chunk(s) for %s", len(new_chunks), path.name
            )
        else:
            logger.info("No new chunks to store for %s", path.name)

        elapsed_ms = (time.perf_counter() - start) * 1000

        # --- 5. Record metrics ---
        self._metrics.record_ingestion(
            document_id=document_id,
            chunks_total=total_chunks,
            chunks_new=len(new_chunks),
            processing_ms=elapsed_ms,
        )

        status = "success" if new_chunks else "all_duplicates"
        response = IngestResponse(
            status=status,
            document_id=document_id,
            filename=path.name,
            total_chunks=total_chunks,
            new_chunks=len(new_chunks),
            skipped_chunks=skipped_count,
            processing_time_ms=round(elapsed_ms, 2),
        )
        logger.info(
            "Ingestion complete for %s: %s (%.1fms)",
            path.name,
            status,
            elapsed_ms,
        )
        return response

    def ingest_directory(
        self,
        dir_path: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[IngestResponse]:
        """Ingest all supported files in a directory.

        Files that fail to process are logged but do not halt the batch.
        Subdirectories are traversed recursively.

        Args:
            dir_path: Path to the directory to scan.
            chunk_size: Override chunk size for all files.
            chunk_overlap: Override chunk overlap for all files.

        Returns:
            A list of ``IngestResponse`` objects, one per processed file.

        Raises:
            FileNotFoundError: If the directory does not exist.
        """
        directory = Path(dir_path).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        supported = set(DocumentLoaderFactory.supported_extensions())
        results: list[IngestResponse] = []

        files = sorted(
            f
            for f in directory.rglob("*")
            if f.is_file() and f.suffix.lower() in supported
        )
        logger.info(
            "Found %d supported file(s) in %s", len(files), directory
        )

        for file in files:
            try:
                response = self.ingest_file(
                    str(file),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                results.append(response)
            except Exception as exc:
                logger.error(
                    "Failed to ingest %s: %s", file.name, exc, exc_info=True
                )
                results.append(
                    IngestResponse(
                        status=f"error: {exc}",
                        document_id=generate_document_id(str(file)),
                        filename=file.name,
                        total_chunks=0,
                        new_chunks=0,
                        skipped_chunks=0,
                        processing_time_ms=0.0,
                    )
                )

        logger.info(
            "Directory ingestion complete: %d file(s) processed", len(results)
        )
        return results
