"""
Configuration package for the RAG application.

Exports the centralized settings accessor for use across all modules.
"""

from app.config.settings import Settings, get_settings

__all__ = ["Settings", "get_settings"]
