# app/tools/base.py

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from datetime import datetime
from loguru import logger


class BaseTool(ABC):
    """
    Abstract base class for all agent tools.

    A "tool" is any function an agent can call to get information
    or take an action in the world.

    Examples of tools:
    - Web search (get current info from internet)
    - Calculator (do math)
    - Database query (get stored data)
    - API call (get weather, stock prices etc.)

    Every tool MUST implement:
    - name: What the agent calls this tool
    - description: What the tool does (agent reads this to decide which to use)
    - run(): The actual tool logic
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        logger.debug(f"🔧 Tool registered: {self.name}")

    @abstractmethod
    def run(self, query: str, **kwargs) -> Dict[str, Any]:
        """
        Execute the tool with a query string.

        Args:
            query: What to search/calculate/look up

        Returns:
            {
                "tool": "tool_name",
                "query": "what was searched",
                "success": True/False,
                "results": [...],     ← Tool-specific results
                "error": None,
                "timestamp": "..."
            }
        """
        pass

    def _build_result(
        self,
        success: bool,
        results: Any,
        error: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Standard result format for ALL tools."""
        return {
            "tool": self.name,
            "success": success,
            "results": results,
            "error": error,
            "metadata": metadata or {},
            "timestamp": datetime.utcnow().isoformat(),
        }