# app/core/config.py

from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import List, Optional
from enum import Enum
from typing import List, Optional   # add Optional here


class Environment(str, Enum):
    """
    Deployment environment.
    Controls logging level, debug mode, CORS, rate limiting.
    """
    DEVELOPMENT = "development"
    STAGING     = "staging"
    PRODUCTION  = "production"


class Settings(BaseSettings):
    """
    All application settings — loaded from environment / .env file.
    Pydantic validates types and raises clear errors for missing values.
    """

    # ── App Identity ──────────────────────────────────────
    APP_NAME:        str         = "Autonomous AI Agent"
    APP_VERSION:     str         = "1.0.0"
    APP_DESCRIPTION: str         = "Multi-agent research system powered by Groq"
    ENVIRONMENT:     Environment = Environment.DEVELOPMENT

    # ── Groq LLM ──────────────────────────────────────────
    GROQ_API_KEY:    str                    # Required — no default
    GROQ_MODEL:      str = "llama-3.1-8b-instant"
    GROQ_MAX_TOKENS: int = 2048
    GROQ_TIMEOUT:    int = 30              # Seconds before giving up

    # ── Server ────────────────────────────────────────────
    HOST:            str = "0.0.0.0"
    PORT:            int = 8000
    WORKERS:         int = 1               # Increase for production

    # ── Tool API Keys ─────────────────────────────────────────────
    TAVILY_API_KEY: Optional[str] = None 

    # ── Rate Limiting ─────────────────────────────────────
    RATE_LIMIT_ENABLED:  bool = True
    RATE_LIMIT_REQUESTS: int  = 30        # Requests per window
    RATE_LIMIT_WINDOW:   int  = 60        # Window in seconds

    # ── Memory & Cache ────────────────────────────────────
    MEMORY_DIR:              str   = "data/memory"
    CACHE_DEFAULT_TTL_HOURS: float = 24.0
    CACHE_MAX_ENTRIES:       int   = 1000

    # ── Pipeline ──────────────────────────────────────────
    PIPELINE_MAX_RETRIES:   int   = 2
    PIPELINE_PASS_THRESHOLD: float = 6.0

    # ── MongoDB (for Step 6+ upgrade) ─────────────────────
    MONGODB_URL: str = "mongodb://localhost:27017"
    DB_NAME:     str = "agent_memory"
    USE_MONGODB: bool = False             # Switch to True to enable

    # ── CORS ──────────────────────────────────────────────
    CORS_ORIGINS: List[str] = ["*"]      # Lock down in production!

    # ── Server ────────────────────────────────────────────────────
    HOST:    str = "0.0.0.0"
    PORT:    int = 8000           
    WORKERS: int = 1

    # ── Logging ───────────────────────────────────────────
    LOG_LEVEL:    str  = "DEBUG"
    LOG_DIR:      str  = "logs"
    LOG_JSON:     bool = False           # True = JSON logs for log aggregators

    # ─────────────────────────────────────────────────────
    # Computed Properties
    # ─────────────────────────────────────────────────────

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == Environment.DEVELOPMENT

    @property
    def debug(self) -> bool:
        """Debug mode only in development."""
        return self.ENVIRONMENT == Environment.DEVELOPMENT

    @property
    def effective_log_level(self) -> str:
        """Log level based on environment if not explicitly set."""
        if self.ENVIRONMENT == Environment.PRODUCTION:
            return "INFO"
        return self.LOG_LEVEL

    class Config:
        env_file          = ".env"
        env_file_encoding = "utf-8"
        # Allow extra fields (don't crash on unknown env vars)
        extra             = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """
    Return the singleton Settings object.
    Cached after first call — reads .env only once.
    """
    return Settings()