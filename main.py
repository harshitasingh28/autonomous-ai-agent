# main.py

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from app.core.config     import get_settings
from app.core.logging    import setup_logging
from app.core.exceptions import AgentException
from app.core.middleware import (
    RequestTrackingMiddleware,
    RateLimitMiddleware,
    agent_exception_handler,
)
from app.api.v1 import api_v1_router
from fastapi.staticfiles import StaticFiles
from fastapi.responses   import FileResponse

settings = get_settings()


# ─────────────────────────────────────────────────────────────────────────────
# Startup & Shutdown
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: runs before first request
    Shutdown: runs after last request

    Startup tasks:
    - Configure logging
    - Create required directories
    - Validate critical config
    - Warm up connections (optional)
    """

    # ── STARTUP ───────────────────────────────────────────
    setup_logging()

    # Create required directories
    for directory in [settings.MEMORY_DIR, settings.LOG_DIR, "data"]:
        os.makedirs(directory, exist_ok=True)

    # Validate critical config at startup
    if not settings.GROQ_API_KEY:
        logger.critical(
            "❌ GROQ_API_KEY is not set! "
            "Add it to your .env file."
        )
        raise RuntimeError("GROQ_API_KEY missing")

    logger.info(f"")
    logger.info(f"  ╔══════════════════════════════════════╗")
    logger.info(f"  ║   {settings.APP_NAME:<36}║")
    logger.info(f"  ║   Version  : {settings.APP_VERSION:<25}║")
    logger.info(f"  ║   Env      : {settings.ENVIRONMENT:<25}║")
    logger.info(f"  ║   Model    : {settings.GROQ_MODEL:<25}║")
    logger.info(f"  ║   Docs     : http://localhost:{settings.PORT}/docs  ║")
    logger.info(f"  ╚══════════════════════════════════════╝")
    logger.info(f"")

    yield  # ← Application runs here

    # ── SHUTDOWN ──────────────────────────────────────────
    logger.info("🛑 Shutting down gracefully...")


# ─────────────────────────────────────────────────────────────────────────────
# Create App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = settings.APP_NAME,
    version     = settings.APP_VERSION,
    description = settings.APP_DESCRIPTION,
    debug       = settings.debug,
    lifespan    = lifespan,

    # Disable docs in production for security
    docs_url    = "/docs"    if not settings.is_production else None,
    redoc_url   = "/redoc"   if not settings.is_production else None,
    openapi_url = "/openapi.json" if not settings.is_production else None,
)


# ─────────────────────────────────────────────────────────────────────────────
# Middleware (order matters — first added = outermost = runs last)
# ─────────────────────────────────────────────────────────────────────────────

# 1. CORS — must be first
app.add_middleware(
    CORSMiddleware,
    allow_origins     = settings.CORS_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# 2. Rate limiting
if settings.RATE_LIMIT_ENABLED:
    app.add_middleware(
        RateLimitMiddleware,
        max_requests   = settings.RATE_LIMIT_REQUESTS,
        window_seconds = settings.RATE_LIMIT_WINDOW,
    )

# 3. Request tracking (innermost — runs first on request)
app.add_middleware(RequestTrackingMiddleware)


# ─────────────────────────────────────────────────────────────────────────────
# Exception Handlers
# ─────────────────────────────────────────────────────────────────────────────

# Register our custom exception handler
app.add_exception_handler(AgentException, agent_exception_handler)

# Catch-all for unexpected errors
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"💥 Unhandled exception | request_id={request_id} | {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error":      True,
            "error_code": "INTERNAL_SERVER_ERROR",
            "message":    "An unexpected error occurred. Please try again.",
            "request_id": request_id,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

app.include_router(api_v1_router)

frontend_dir = "frontend"
if os.path.exists(frontend_dir):
    app.mount(
        "/static",
        StaticFiles(directory=frontend_dir),
        name="static",
    )

    @app.get("/ui", tags=["Frontend"])
    async def serve_frontend():
        """Serve the frontend UI."""
        return FileResponse(f"{frontend_dir}/index.html")

    logger.info("🎨 Frontend UI available at: http://localhost:8000/ui")


@app.get("/", tags=["Root"])
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status":  "running",
        "docs":    "/docs",
        "health":  "/api/v1/health",
    }



# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import uvicorn
    import os

    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        "main:app",
        host      = "0.0.0.0",    
        port      = port,          
        reload    = False,         
        log_level = "info",
    )