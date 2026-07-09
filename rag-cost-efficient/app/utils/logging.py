"""
Structured logging configuration for the RAG application.

Provides a JSON-like structured log format with ISO-8601 timestamps,
log level, module name, and message.  Call ``configure_logging`` once
at application startup; use ``get_logger`` everywhere else.
"""

import logging
import sys
from datetime import datetime, timezone


class StructuredFormatter(logging.Formatter):
    """Formatter that emits structured, machine-parsable log lines.

    Each log record is rendered as a key=value line suitable for
    structured-log aggregation systems while remaining human-readable.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record into a structured string.

        Args:
            record: The log record to format.

        Returns:
            A structured log line with timestamp, level, module, and message.
        """
        timestamp = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).isoformat()
        level = record.levelname
        module = record.name
        message = record.getMessage()

        # Build the base structured line
        log_line = (
            f'{{"timestamp": "{timestamp}", '
            f'"level": "{level}", '
            f'"module": "{module}", '
            f'"message": "{self._escape(message)}"'
        )

        # Append exception info when present
        if record.exc_info and record.exc_info[0] is not None:
            exc_text = self.formatException(record.exc_info)
            log_line += f', "exception": "{self._escape(exc_text)}"'

        log_line += "}"
        return log_line

    @staticmethod
    def _escape(text: str) -> str:
        """Escape characters that would break JSON string literals.

        Args:
            text: Raw string to escape.

        Returns:
            Escaped string safe for embedding in a JSON value.
        """
        return (
            text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger with the structured formatter.

    Should be called exactly once during application startup.

    Args:
        level: Logging level name (e.g. ``"DEBUG"``, ``"INFO"``).
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredFormatter())

    root_logger = logging.getLogger()
    # Clear any existing handlers to avoid duplicate output
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)

    # Suppress noisy third-party loggers
    for noisy in ("chromadb", "httpx", "httpcore", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for the given module.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.

    Returns:
        A ``logging.Logger`` instance.
    """
    return logging.getLogger(name)
