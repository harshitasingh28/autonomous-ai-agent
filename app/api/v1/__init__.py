# app/api/v1/__init__.py

from fastapi import APIRouter
from app.api.v1.routes import health, agent

# This is the "main v1 router" — it includes all v1 routes
api_v1_router = APIRouter(prefix="/api/v1")  # All v1 routes start with /api/v1

# Register each route module with its own prefix
api_v1_router.include_router(health.router)               # → /api/v1/health
api_v1_router.include_router(agent.router, prefix="/agent") # → /api/v1/agent/run