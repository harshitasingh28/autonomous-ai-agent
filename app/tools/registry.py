# app/tools/registry.py  — REPLACE entire file

from typing import Dict, List, Optional
from loguru import logger

from app.tools.base           import BaseTool
from app.tools.search         import WebSearchTool, LLMKnowledgeTool
from app.tools.tavily         import TavilySearchTool
from app.tools.wikipedia      import WikipediaTool
from app.tools.arxiv          import ArXivTool


class ToolRegistry:
    """
    Central registry for all agent tools.

    Now with 5 tools — agent picks the best one per query.
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool
        logger.info(f"🔧 Tool registered: {tool.name}")

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict]:
        """Return tool list with availability status."""
        tools = []
        for tool in self._tools.values():
            info = {
                "name":        tool.name,
                "description": tool.description,
            }
            # Flag Tavily availability
            if hasattr(tool, 'is_available'):
                info["available"] = tool.is_available
            else:
                info["available"] = True
            tools.append(info)
        return tools

    def run_tool(self, name: str, query: str, **kwargs) -> Dict:
        """Run a tool by name with smart fallback."""
        tool = self.get(name)

        # Smart fallback chain
        if not tool:
            logger.warning(f"⚠️  Tool '{name}' not found")
            tool = self._get_fallback(name)

        # If Tavily is selected but unavailable, fall back
        if name == "tavily_search":
            tavily = self.get("tavily_search")
            if tavily and hasattr(tavily, 'is_available') and not tavily.is_available:
                logger.info("⚡ Tavily unavailable → using web_search")
                tool = self.get("web_search")

        return tool.run(query, **kwargs)

    def _get_fallback(self, attempted_name: str) -> BaseTool:
        """Get best fallback tool when requested tool not found."""
        fallback_chain = [
            "tavily_search",
            "web_search",
            "llm_knowledge",
        ]
        for name in fallback_chain:
            tool = self.get(name)
            if tool:
                return tool
        # Should never reach here
        return list(self._tools.values())[0]

    def get_tool_descriptions_for_llm(self) -> str:
        """
        Format tool descriptions for the LLM tool selector.
        More detailed than list_tools() — includes USE WHEN guidance.
        """
        descriptions = {
            "tavily_search": (
                "BEST for: current events, recent news, factual web research, "
                "any topic needing fresh information from the internet. "
                "Returns AI-optimized results with relevance scores."
            ),
            "wikipedia": (
                "BEST for: definitions, concepts, history, biographies, "
                "scientific explanations, background knowledge. "
                "Returns encyclopedic depth. Great for 'what is X?' questions."
            ),
            "arxiv_search": (
                "BEST for: AI/ML research papers, technical architectures, "
                "scientific papers, 'what paper introduced X?', "
                "cutting-edge research. Returns academic paper abstracts."
            ),
            "web_search": (
                "FALLBACK for: general web search when Tavily is unavailable. "
                "Use only if tavily_search fails."
            ),
            "llm_knowledge": (
                "BEST for: simple definitions, well-known facts, "
                "explanations that don't need current information, "
                "quick answers to clear questions. Fastest option."
            ),
        }

        lines = []
        for tool in self.list_tools():
            name   = tool["name"]
            detail = descriptions.get(name, tool["description"])
            avail  = "" if tool.get("available", True) else " [UNAVAILABLE]"
            lines.append(f"- {name}{avail}: {detail}")

        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Build registry with all tools
# ─────────────────────────────────────────────────────────────────────────────

def _build_registry() -> ToolRegistry:
    registry = ToolRegistry()

    # Register in priority order
    registry.register(TavilySearchTool())     # Best — AI-optimized search
    registry.register(WikipediaTool())         # Deep encyclopedic knowledge
    registry.register(ArXivTool())             # Academic papers
    registry.register(WebSearchTool())         # Fallback web search
    registry.register(LLMKnowledgeTool())      # Always available

    available = [
        t["name"] for t in registry.list_tools()
        if t.get("available", True)
    ]
    logger.info(f"✅ Tool registry ready | tools={available}")
    return registry


tool_registry = _build_registry()


def get_tool_registry() -> ToolRegistry:
    return tool_registry