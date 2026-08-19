# app/core/exceptions.py

from typing import Any, Dict, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Base Exception
# ─────────────────────────────────────────────────────────────────────────────

class AgentException(Exception):
    """
    Base exception for all agent system errors.

    WHY custom exceptions?
    - Every error has a machine-readable error_code
    - Frontend can show specific messages per error type
    - Logging captures structured error info
    - Easy to add new error types without changing handlers
    """

    def __init__(
        self,
        message:    str,
        error_code: str            = "AGENT_ERROR",
        status_code: int           = 500,
        details:    Optional[Dict] = None,
    ):
        super().__init__(message)
        self.message     = message
        self.error_code  = error_code
        self.status_code = status_code
        self.details     = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to API-safe dict."""
        return {
            "error":      True,
            "error_code": self.error_code,
            "message":    self.message,
            "details":    self.details,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Specific Exception Types
# ─────────────────────────────────────────────────────────────────────────────

class ConfigurationError(AgentException):
    """Raised when required config/env vars are missing."""
    def __init__(self, message: str, missing_key: str = ""):
        super().__init__(
            message     = message,
            error_code  = "CONFIGURATION_ERROR",
            status_code = 500,
            details     = {"missing_key": missing_key},
        )


class LLMError(AgentException):
    """Raised when the LLM API fails."""
    def __init__(self, message: str, model: str = "", attempt: int = 0):
        super().__init__(
            message     = message,
            error_code  = "LLM_ERROR",
            status_code = 503,      # 503 = service unavailable
            details     = {"model": model, "attempt": attempt},
        )


class PlannerError(AgentException):
    """Raised when the Planner Agent fails."""
    def __init__(self, message: str, query: str = ""):
        super().__init__(
            message     = message,
            error_code  = "PLANNER_ERROR",
            status_code = 500,
            details     = {"query": query[:100]},
        )


class ResearchError(AgentException):
    """Raised when the Researcher Agent fails."""
    def __init__(self, message: str, tool: str = ""):
        super().__init__(
            message     = message,
            error_code  = "RESEARCH_ERROR",
            status_code = 500,
            details     = {"tool": tool},
        )


class MemoryError(AgentException):
    """Raised when memory read/write fails."""
    def __init__(self, message: str, operation: str = ""):
        super().__init__(
            message     = message,
            error_code  = "MEMORY_ERROR",
            status_code = 500,
            details     = {"operation": operation},
        )


class RateLimitError(AgentException):
    """Raised when a client exceeds the rate limit."""
    def __init__(self, message: str = "Too many requests", retry_after: int = 60):
        super().__init__(
            message     = message,
            error_code  = "RATE_LIMIT_ERROR",
            status_code = 429,      # 429 = Too Many Requests
            details     = {"retry_after_seconds": retry_after},
        )


class ValidationError(AgentException):
    """Raised when request data fails validation."""
    def __init__(self, message: str, field: str = ""):
        super().__init__(
            message     = message,
            error_code  = "VALIDATION_ERROR",
            status_code = 422,      # 422 = Unprocessable Entity
            details     = {"field": field},
        )


class SessionNotFoundError(AgentException):
    """Raised when a requested session doesn't exist."""
    def __init__(self, session_id: str):
        super().__init__(
            message     = f"Session '{session_id}' not found",
            error_code  = "SESSION_NOT_FOUND",
            status_code = 404,
            details     = {"session_id": session_id},
        )