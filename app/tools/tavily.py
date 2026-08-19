# app/tools/tavily.py

from typing import Any, Dict, List, Optional
from loguru import logger

from app.tools.base import BaseTool


class TavilySearchTool(BaseTool):
    """
    Tavily Search — purpose-built for AI agent research.

    WHY Tavily over regular Google/DuckDuckGo?
    - Returns AI-optimized summaries (not raw HTML)
    - Filters out ads and irrelevant content automatically
    - Provides relevance scores for each result
    - Designed specifically for LLM consumption
    - Free tier: 1000 searches/month

    Best for:
    - Current events and recent news
    - Factual research questions
    - Technical topics needing web sources
    - Any query needing fresh, accurate information

    Get your free key at: https://tavily.com
    """

    def __init__(self):
        super().__init__(
            name="tavily_search",
            description=(
                "Best tool for current information, news, recent events, "
                "and factual research. Returns AI-optimized web search results "
                "with relevance scores. Use for most research queries."
            ),
        )
        self._client = None
        self._available = False
        self._init_client()

    def _init_client(self):
        """
        Initialize Tavily client.
        Gracefully handles missing API key — falls back to DuckDuckGo.
        """
        try:
            from app.core.config import get_settings
            settings = get_settings()

            if not settings.TAVILY_API_KEY:
                logger.warning(
                    "⚠️  TAVILY_API_KEY not set. "
                    "Tavily search disabled. "
                    "Get a free key at tavily.com"
                )
                return

            from tavily import TavilyClient
            self._client    = TavilyClient(api_key=settings.TAVILY_API_KEY)
            self._available = True
            logger.info("✅ Tavily search tool ready")

        except ImportError:
            logger.warning("⚠️  tavily-python not installed. Run: pip install tavily-python")
        except Exception as e:
            logger.warning(f"⚠️  Tavily init failed: {e}")

    @property
    def is_available(self) -> bool:
        return self._available

    def run(self, query: str, max_results: int = 5, **kwargs) -> Dict[str, Any]:
        """
        Search using Tavily API.

        Args:
            query:       Search query string
            max_results: Number of results to return (max 10)

        Returns:
            Standard tool result with Tavily results
        """
        if not self._available:
            logger.warning("⚠️  Tavily unavailable — using fallback")
            return self._fallback_search(query, max_results)

        logger.info(f"🔍 Tavily search | query='{query[:60]}'")

        try:
            # ── Call Tavily API ───────────────────────────
            response = self._client.search(
                query              = query,
                max_results        = max_results,
                search_depth       = "advanced",  # "basic" is faster, "advanced" is thorough
                include_answer     = True,         # Get a direct AI answer
                include_raw_content= False,        # Skip raw HTML (we want clean text)
            )

            results = self._parse_results(response)

            logger.success(
                f"✅ Tavily results | "
                f"count={len(results)} | "
                f"has_answer={bool(response.get('answer'))}"
            )

            return self._build_result(
                success  = True,
                results  = results,
                metadata = {
                    "query":        query,
                    "result_count": len(results),
                    "source":       "tavily",
                    "has_answer":   bool(response.get("answer")),
                },
            )

        except Exception as e:
            logger.error(f"❌ Tavily search failed: {e}")
            # Fall back to DuckDuckGo on failure
            return self._fallback_search(query, max_results)

    def _parse_results(self, response: Dict) -> List[Dict]:
        """
        Parse Tavily's response into our standard result format.

        Tavily returns:
        {
            "answer": "Direct AI answer...",
            "results": [
                {
                    "title": "...",
                    "url": "...",
                    "content": "Clean text snippet...",
                    "score": 0.95,
                }
            ]
        }
        """
        results = []

        # ── Direct answer (highest priority) ──────────────
        if response.get("answer"):
            results.append({
                "title":   "Direct Answer",
                "content": response["answer"],
                "url":     "",
                "source":  "Tavily AI",
                "type":    "direct_answer",
                "score":   1.0,
            })

        # ── Web results ────────────────────────────────────
        for item in response.get("results", []):
            results.append({
                "title":   item.get("title", "")[:150],
                "content": item.get("content", "")[:800],  # Trim long content
                "url":     item.get("url", ""),
                "source":  self._extract_domain(item.get("url", "")),
                "type":    "web_result",
                "score":   round(item.get("score", 0.0), 3),
            })

        # Sort by relevance score (highest first)
        results.sort(key=lambda r: r.get("score", 0), reverse=True)
        return results

    def _extract_domain(self, url: str) -> str:
        """Extract domain name from URL for display."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            domain = parsed.netloc.replace("www.", "")
            return domain or "Web"
        except Exception:
            return "Web"

    def _fallback_search(self, query: str, max_results: int) -> Dict[str, Any]:
        """Fall back to DuckDuckGo when Tavily is unavailable."""
        logger.info(f"🔄 Falling back to DuckDuckGo for: {query[:50]}")
        from app.tools.search import WebSearchTool
        fallback = WebSearchTool()
        return fallback.run(query, max_results=max_results)