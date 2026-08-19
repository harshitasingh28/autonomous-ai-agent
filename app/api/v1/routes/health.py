# app/api/v1/routes/health.py

import time
import os
import platform
from datetime import datetime
from typing import Dict, Any

from fastapi  import APIRouter
from loguru   import logger

from app.core.config      import get_settings
from app.services.llm     import llm_service
from app.memory.store     import JSONStore
from app.memory.cache     import research_cache

router   = APIRouter()
settings = get_settings()

# Track when the server started (for uptime calculation)
_SERVER_START_TIME = time.time()


def _check_groq() -> Dict[str, Any]:
    """Verify Groq API is reachable with a minimal test call."""
    try:
        t = time.time()
        llm_service.simple_query(
            prompt        = "Reply with only the word: OK",
            system_prompt = "You are a health check. Reply only 'OK'.",
            temperature   = 0.0,
        )
        latency_ms = round((time.time() - t) * 1000)
        return {
            "status":        "healthy",
            "latency_ms":    latency_ms,
            "model":         llm_service.default_model,
        }
    except Exception as e:
        return {
            "status":  "unhealthy",
            "error":   str(e)[:100],
            "model":   llm_service.default_model,
        }


def _check_memory() -> Dict[str, Any]:
    """Verify the memory/storage layer is readable and writable."""
    try:
        t = time.time()
        store = JSONStore("health_check")

        # Write test
        store.save("ping", {"value": "pong", "timestamp": datetime.utcnow().isoformat()})

        # Read test
        record = store.get("ping")
        if not record or record.get("value") != "pong":
            raise RuntimeError("Read-after-write failed")

        # Clean up
        store.delete("ping")

        latency_ms = round((time.time() - t) * 1000)

        # Get overall memory stats
        cache_stats = research_cache.get_stats()

        return {
            "status":          "healthy",
            "latency_ms":      latency_ms,
            "storage":         "json_files",
            "cache_entries":   cache_stats.get("active_entries", 0),
            "cache_hits":      cache_stats.get("total_cache_hits", 0),
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)[:100]}


def _check_disk() -> Dict[str, Any]:
    """Check available disk space."""
    try:
        stat   = os.statvfs(".") if hasattr(os, "statvfs") else None
        if stat:
            free_gb  = round((stat.f_bavail * stat.f_frsize) / (1024**3), 2)
            total_gb = round((stat.f_blocks * stat.f_frsize) / (1024**3), 2)
            used_pct = round((1 - stat.f_bavail / stat.f_blocks) * 100, 1)
            status   = "healthy" if free_gb > 1 else "warning"
        else:
            # Windows fallback
            import shutil
            total, used, free = shutil.disk_usage(".")
            free_gb  = round(free  / (1024**3), 2)
            total_gb = round(total / (1024**3), 2)
            used_pct = round((used / total) * 100, 1)
            status   = "healthy" if free_gb > 1 else "warning"

        return {
            "status":        status,
            "free_gb":       free_gb,
            "total_gb":      total_gb,
            "used_percent":  used_pct,
        }
    except Exception as e:
        return {"status": "unknown", "error": str(e)[:100]}


# ─────────────────────────────────────────────────────────────────────────────
# Health Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    summary="Quick Health Check",
    tags=["System"],
)
async def health_check():
    """
    Lightweight health check — returns immediately.
    Used by load balancers and container orchestrators (K8s, Docker).
    Should ALWAYS be fast (<50ms).
    """
    return {
        "status":  "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "env":     settings.ENVIRONMENT,
        "uptime_s": round(time.time() - _SERVER_START_TIME),
    }


@router.get(
    "/health/full",
    summary="Full System Health Dashboard",
    tags=["System"],
)
async def full_health():
    """
    Deep health check — tests every component.

    Checks:
    - ✅ Groq API connectivity + latency
    - ✅ Memory/storage read-write
    - ✅ Disk space
    - ✅ System info

    Use this for monitoring dashboards.
    NOT recommended for load balancer checks (too slow).
    """
    logger.info("🏥 Full health check requested")
    check_start = time.time()

    # Run all checks
    groq_health   = _check_groq()
    memory_health = _check_memory()
    disk_health   = _check_disk()

    # Overall status: healthy only if ALL critical components pass
    critical_components = [groq_health, memory_health]
    overall = (
        "healthy"
        if all(c["status"] == "healthy" for c in critical_components)
        else "degraded"
    )

    total_check_ms = round((time.time() - check_start) * 1000)

    return {
        "status":         overall,
        "timestamp":      datetime.utcnow().isoformat(),
        "uptime_s":       round(time.time() - _SERVER_START_TIME),
        "total_check_ms": total_check_ms,

        # App info
        "app": {
            "name":        settings.APP_NAME,
            "version":     settings.APP_VERSION,
            "environment": settings.ENVIRONMENT,
            "debug":       settings.debug,
        },

        # System info
        "system": {
            "python":   platform.python_version(),
            "platform": platform.system(),
            "disk":     disk_health,
        },

        # Component health
        "components": {
            "groq_llm": groq_health,
            "memory":   memory_health,
        },

        # Feature flags (useful for debugging)
        "features": {
            "rate_limiting":  settings.RATE_LIMIT_ENABLED,
            "cache_enabled":  True,
            "max_retries":    settings.PIPELINE_MAX_RETRIES,
            "pass_threshold": settings.PIPELINE_PASS_THRESHOLD,
        },
    }


@router.get(
    "/health/ready",
    summary="Readiness Check",
    tags=["System"],
)
async def readiness():
    """
    Kubernetes readiness probe.
    Returns 200 only when app is READY to serve traffic.
    Returns 503 if any critical component is down.

    Difference from /health:
    - /health → is the process alive? (liveness)
    - /health/ready → is it ready to serve? (readiness)
    """
    # Check if Groq key is configured
    if not settings.GROQ_API_KEY:
        return JSONResponse(
            status_code=503,
            content={"ready": False, "reason": "GROQ_API_KEY not configured"},
        )

    # Check memory dir is writable
    try:
        os.makedirs(settings.MEMORY_DIR, exist_ok=True)
        test_file = f"{settings.MEMORY_DIR}/.write_test"
        with open(test_file, "w") as f:
            f.write("ok")
        os.remove(test_file)
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=503,
            content={"ready": False, "reason": f"Storage not writable: {e}"},
        )

    return {"ready": True, "status": "All systems operational"}