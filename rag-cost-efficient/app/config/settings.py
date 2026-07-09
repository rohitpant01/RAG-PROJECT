"""
Application settings module using Pydantic BaseSettings.

All configuration is driven exclusively by environment variables (or a .env file).
No secrets are hardcoded. Each setting has a sensible default for local development.
"""

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource


class Settings(BaseSettings):
    """Centralized application configuration backed by environment variables.

    Reads from a .env file if present, then from OS-level environment variables.
    Environment variables take precedence over the .env file.

    Attributes:
        CHROMA_PERSIST_DIR: Directory for ChromaDB persistent storage.
        COLLECTION_NAME: Name of the ChromaDB collection.
        CHUNK_SIZE: Default number of characters per text chunk.
        CHUNK_OVERLAP: Default character overlap between consecutive chunks.
        EMBEDDING_MODEL: HuggingFace model identifier for sentence embeddings.
        EMBEDDING_DIMENSION: Dimensionality of the embedding vectors.
        TOP_K: Default number of results to retrieve per query.
        LLM_PROVIDER: Which LLM backend to use ('gemini' or 'openai').
        GEMINI_API_KEY: API key for Google Gemini (optional).
        OPENAI_API_KEY: API key for OpenAI (optional).
        GEMINI_MODEL: Gemini model name to use for generation.
        OPENAI_MODEL: OpenAI model name to use for generation.
        LOG_LEVEL: Logging verbosity level.
        TEMPERATURE: Sampling temperature for LLM generation.
        MAX_TOKENS: Maximum tokens in the LLM response.
    """

    # --- Vector Store ---
    CHROMA_PERSIST_DIR: str = Field(
        default="data/chroma",
        description="Directory for ChromaDB persistent storage.",
    )
    COLLECTION_NAME: str = Field(
        default="rag_documents",
        description="Name of the ChromaDB collection.",
    )

    # --- Chunking ---
    CHUNK_SIZE: int = Field(
        default=500,
        description="Default number of characters per text chunk.",
    )
    CHUNK_OVERLAP: int = Field(
        default=100,
        description="Default character overlap between consecutive chunks.",
    )

    # --- Embeddings ---
    EMBEDDING_MODEL: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace model identifier for sentence embeddings.",
    )
    EMBEDDING_DIMENSION: int = Field(
        default=384,
        description="Dimensionality of the embedding vectors.",
    )

    # --- Retrieval ---
    TOP_K: int = Field(
        default=5,
        description="Default number of results to retrieve per query.",
    )

    # --- LLM ---
    LLM_PROVIDER: str = Field(
        default="gemini",
        description="Which LLM backend to use ('gemini' or 'openai').",
    )
    GEMINI_API_KEY: Optional[str] = Field(
        default=None,
        description="API key for Google Gemini.",
    )
    OPENAI_API_KEY: Optional[str] = Field(
        default=None,
        description="API key for OpenAI.",
    )
    GEMINI_MODEL: str = Field(
        default="gemini-2.5-flash",
        description="Gemini model name to use for generation.",
    )
    OPENAI_MODEL: str = Field(
        default="gpt-4o-mini",
        description="OpenAI model name to use for generation.",
    )

    # --- Generation Parameters ---
    TEMPERATURE: float = Field(
        default=0.1,
        description="Sampling temperature for LLM generation.",
    )
    MAX_TOKENS: int = Field(
        default=1024,
        description="Maximum tokens in the LLM response.",
    )

    # --- Logging ---
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging verbosity level.",
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Prioritise .env file settings over OS environment variables."""
        return (init_settings, dotenv_settings, env_settings, file_secret_settings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton application settings instance.

    Uses ``lru_cache`` so the .env file is only read once per process.

    Returns:
        Settings: The fully-resolved settings object.
    """
    return Settings()
