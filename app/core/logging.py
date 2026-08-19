# app/core/logging.py

import sys
import os
from loguru import logger
from app.core.config import get_settings

settings = get_settings()


def setup_logging():
    """
    Configure application-wide logging.

    Development: colorful, human-readable logs in terminal
    Production:  JSON-structured logs for log aggregators
                 (Datadog, CloudWatch, Elasticsearch)

    Called ONCE at startup in main.py.
    """
    # Remove default handler
    logger.remove()

    # Create log directory
    os.makedirs(settings.LOG_DIR, exist_ok=True)

    log_level = settings.effective_log_level

    if settings.LOG_JSON:
        # ── Production: JSON structured logs ──────────────
        # Each log line is a valid JSON object
        # Perfect for log aggregators to parse and index
        json_format = (
            '{{"time":"{time:YYYY-MM-DDTHH:mm:ss.SSSZ}",'
            '"level":"{level}",'
            '"name":"{name}",'
            '"line":{line},'
            '"message":"{message}"}}'
        )

        logger.add(
            sys.stdout,
            format    = json_format,
            level     = log_level,
            colorize  = False,
            serialize = False,
        )
    else:
        # ── Development: Pretty colored logs ──────────────
        dev_format = (
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        )

        logger.add(
            sys.stdout,
            format   = dev_format,
            level    = log_level,
            colorize = True,
        )

    # ── File logging (always on) ──────────────────────────
    logger.add(
        f"{settings.LOG_DIR}/app.log",
        format    = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{line} | {message}",
        level     = "INFO",
        rotation  = "10 MB",      # New file when this one hits 10MB
        retention = "7 days",     # Auto-delete files older than 7 days
        compression = "zip",      # Compress old files
        enqueue   = True,         # Thread-safe async writing
    )

    # Separate error log — only errors and above
    logger.add(
        f"{settings.LOG_DIR}/errors.log",
        format    = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{line} | {message}",
        level     = "ERROR",
        rotation  = "5 MB",
        retention = "30 days",    # Keep errors longer
        compression = "zip",
        enqueue   = True,
    )

    logger.info(
        f"✅ Logging ready | "
        f"level={log_level} | "
        f"json={settings.LOG_JSON} | "
        f"env={settings.ENVIRONMENT}"
    )