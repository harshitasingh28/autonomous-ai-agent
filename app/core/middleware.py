# app/core/middleware.py

import time
import uuid
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from loguru import logger

from app.core.exceptions import AgentException, RateLimitError
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Request Tracking Middleware
# ─────────────────────────────────────────────────────────────────────────────

class RequestTrackingMiddleware(BaseHTTPMiddleware):
    """
    Adds a unique ID to every request and logs timing.

    WHY?
    - Every log line includes request_id → easy to trace one request
    - Response time tracked → spot slow endpoints instantly
    - Client gets X-Request-ID header → they can report it for support

    Before request:  assign request_id, log incoming request
    After response:  log duration, status code
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Generate a short unique ID for this request
        request_id = str(uuid.uuid4())[:8]

        # Attach to request state so route handlers can access it
        request.state.request_id = request_id
        request.state.start_time = time.time()

        # Log the incoming request
        logger.info(
            f"→ REQUEST  | "
            f"id={request_id} | "
            f"{request.method} {request.url.path} | "
            f"client={request.client.host if request.client else 'unknown'}"
        )

        # Process the request
        try:
            response = await call_next(request)
        except Exception as e:
            # Catch unhandled exceptions at the middleware level
            logger.error(
                f"← UNHANDLED ERROR | "
                f"id={request_id} | "
                f"{request.method} {request.url.path} | "
                f"error={str(e)}"
            )
            return JSONResponse(
                status_code=500,
                content={
                    "error":      True,
                    "error_code": "INTERNAL_ERROR",
                    "message":    "An unexpected error occurred",
                    "request_id": request_id,
                },
            )

        # Calculate response time
        duration_ms = round((time.time() - request.state.start_time) * 1000, 1)

        # Add useful headers to every response
        response.headers["X-Request-ID"]    = request_id
        response.headers["X-Response-Time"] = f"{duration_ms}ms"

        # Log the response
        log_level = "success" if response.status_code < 400 else "warning"
        getattr(logger, log_level)(
            f"← RESPONSE | "
            f"id={request_id} | "
            f"{request.method} {request.url.path} | "
            f"status={response.status_code} | "
            f"took={duration_ms}ms"
        )

        return response


# ─────────────────────────────────────────────────────────────────────────────
# Rate Limiting Middleware
# ─────────────────────────────────────────────────────────────────────────────

class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Simple in-memory rate limiter.

    Limits each IP address to N requests per time window.
    In production, swap this for Redis-based rate limiting.

    Default: 30 requests per 60 seconds per IP.

    WHY rate limit?
    - Prevents one client from hammering the API
    - Protects Groq API quota
    - Prevents runaway costs
    - Basic DDoS protection
    """

    def __init__(
        self,
        app,
        max_requests: int = 30,    # Max requests per window
        window_seconds: int = 60,  # Time window in seconds
    ):
        super().__init__(app)
        self.max_requests   = max_requests
        self.window_seconds = window_seconds

        # Track: {ip: [(timestamp1), (timestamp2), ...]}
        self._request_log: dict = defaultdict(list)

        # Skip rate limiting for these paths
        self.exempt_paths = {"/", "/docs", "/openapi.json", "/api/v1/health"}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip rate limiting for exempt paths
        if request.url.path in self.exempt_paths:
            return await call_next(request)

        # Get client IP
        client_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )

        now = time.time()
        window_start = now - self.window_seconds

        # Clean up old requests outside the window
        self._request_log[client_ip] = [
            t for t in self._request_log[client_ip]
            if t > window_start
        ]

        # Check if over limit
        if len(self._request_log[client_ip]) >= self.max_requests:
            logger.warning(
                f"🚫 Rate limit exceeded | "
                f"ip={client_ip} | "
                f"requests={len(self._request_log[client_ip])}/{self.max_requests}"
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error":        True,
                    "error_code":   "RATE_LIMIT_ERROR",
                    "message":      f"Too many requests. Max {self.max_requests} per {self.window_seconds}s.",
                    "retry_after":  self.window_seconds,
                },
                headers={"Retry-After": str(self.window_seconds)},
            )

        # Record this request
        self._request_log[client_ip].append(now)

        return await call_next(request)


# ─────────────────────────────────────────────────────────────────────────────
# Exception Handler
# ─────────────────────────────────────────────────────────────────────────────

async def agent_exception_handler(request: Request, exc: AgentException) -> JSONResponse:
    """
    Global handler for all AgentException subclasses.

    FastAPI registers this in main.py so ANY route that raises
    an AgentException gets a clean, consistent JSON error response.
    """
    request_id = getattr(request.state, "request_id", "unknown")

    logger.error(
        f"🔴 AgentException | "
        f"request_id={request_id} | "
        f"code={exc.error_code} | "
        f"status={exc.status_code} | "
        f"message={exc.message}"
    )

    response_body = exc.to_dict()
    response_body["request_id"] = request_id

    return JSONResponse(
        status_code=exc.status_code,
        content=response_body,
    )