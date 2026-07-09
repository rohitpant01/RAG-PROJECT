"""
FastAPI middleware for request timing and tracing.

Provides:
- Request ID injection into headers and logging state.
- Request duration measurement and detailed HTTP status logging.
"""

import logging
import time
import uuid
from typing import Callable
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

logger = logging.getLogger(__name__)


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Middleware that measuresrequest latency and assigns unique request IDs.

    Logs HTTP method, path, status code, and processing time in milliseconds.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Process incoming HTTP request, inject ID, and log timing.

        Args:
            request: Incoming FastAPI request.
            call_next: Next endpoint handler or middleware in chain.

        Returns:
            The HTTP response with ``X-Request-ID`` and ``X-Process-Time-Ms`` headers.
        """
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start_time = time.perf_counter()

        # Attach request ID to request state
        request.state.request_id = request_id

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            logger.error(
                "Request failed: %s %s | ID=%s | Time=%.2fms | Error=%s",
                request.method,
                request.url.path,
                request_id,
                duration_ms,
                exc,
                exc_info=True,
            )
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"

        logger.info(
            "HTTP %s %s | Status=%d | ID=%s | Time=%.2fms",
            request.method,
            request.url.path,
            response.status_code,
            request_id,
            duration_ms,
        )
        return response
