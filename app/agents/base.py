# app/agents/base.py

from abc import ABC, abstractmethod    # ABC = Abstract Base Class
from typing import Any, Dict, Optional
from loguru import logger
from datetime import datetime

from app.services.llm import llm_service


class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    Every agent in our system inherits from this class.
    It provides:
    - A standard interface (every agent has a .run() method)
    - Shared LLM access (self.llm)
    - Built-in logging with agent name & timing
    - Shared error handling pattern

    Think of this as the "job description" every agent must follow.
    """

    def __init__(self, name: str, description: str):
        """
        Args:
            name: Human-readable agent name (e.g., "PlannerAgent")
            description: What this agent does (shown in logs)
        """
        self.name = name
        self.description = description
        self.llm = llm_service            # Every agent gets LLM access
        self.created_at = datetime.utcnow()

        logger.info(f"🤖 Agent initialized | name={self.name}")

    @abstractmethod
    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        EVERY agent MUST implement this method.
        This is the main entry point for the agent's work.

        Args:
            input_data: Whatever this agent needs to do its job

        Returns:
            A dict containing the agent's output + metadata
        """
        pass  # Subclasses must override this

    def _log_start(self, task: str):
        """Call at the beginning of run() to log what the agent is doing."""
        logger.info(f"▶️  [{self.name}] Starting | task={task[:80]}...")

    def _log_success(self, result_preview: str):
        """Call at the end of run() to log success."""
        logger.success(f"✅ [{self.name}] Done | result={result_preview[:80]}...")

    def _log_error(self, error: str):
        """Call when something goes wrong."""
        logger.error(f"❌ [{self.name}] Failed | error={error}")

    def _build_result(
        self,
        success: bool,
        output: Any,
        error: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Standard output format for ALL agents.

        Every agent returns the same structure, making it
        easy to chain agents and debug issues.

        Returns:
            {
                "agent": "PlannerAgent",
                "success": True,
                "output": {...},        ← The actual result
                "error": None,
                "metadata": {...},      ← Timing, tokens used, etc.
                "timestamp": "..."
            }
        """
        return {
            "agent": self.name,
            "success": success,
            "output": output,
            "error": error,
            "metadata": metadata or {},
            "timestamp": datetime.utcnow().isoformat(),
        }