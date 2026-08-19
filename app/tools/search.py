# app/tools/search.py

import httpx                          # Async HTTP client for making web requests
import urllib.parse                   # For URL-encoding search queries
from typing import Any, Dict, List, Optional
from loguru import logger

from app.tools.base import BaseTool


class WebSearchTool(BaseTool):
    """
    Web search tool using DuckDuckGo Instant Answer API.

    WHY DuckDuckGo?
    - Free — no API key required
    - No rate limit issues for development
    - Returns clean JSON
    - Privacy-friendly

    Later you can swap this for:
    - Tavily API (better for AI agents, has a free tier)
    - SerpAPI (Google results)
    - Brave Search API
    """

    # DuckDuckGo Instant Answer API endpoint
    DDG_API_URL = "https://api.duckduckgo.com/"

    def __init__(self):
        super().__init__(
            name="web_search",
            description=(
                "Search the web for current information. "
                "Use for recent events, facts, news, technical topics."
            ),
        )

    def run(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """
        Search the web for the given query.

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            Standard tool result with list of search results
        """
        logger.info(f"🌐 Web search | query='{query}'")

        try:
            # ── Call DuckDuckGo API ───────────────────────
            results = self._search_ddg(query, max_results)

            # ── If DDG returns nothing, use LLM fallback ──
            if not results:
                logger.warning(f"⚠️ DDG returned no results for: {query}")
                results = self._search_fallback(query)

            logger.success(f"✅ Search complete | results={len(results)}")

            return self._build_result(
                success=True,
                results=results,
                metadata={
                    "query": query,
                    "result_count": len(results),
                    "source": "duckduckgo",
                },
            )

        except Exception as e:
            logger.error(f"❌ Search failed: {e}")

            # Even on failure, try the fallback
            fallback = self._search_fallback(query)
            return self._build_result(
                success=True,         # Fallback succeeded
                results=fallback,
                error=str(e),
                metadata={"source": "fallback", "original_error": str(e)},
            )

    def _search_ddg(self, query: str, max_results: int) -> List[Dict]:
        """
        Query DuckDuckGo Instant Answer API.

        DuckDuckGo has two useful endpoints:
        1. Instant Answer API (what we use) — quick facts, definitions
        2. HTML scraping — more results but harder to parse

        Returns a list of result dicts.
        """
        # URL-encode the query (spaces → %20, etc.)
        encoded_query = urllib.parse.quote(query)

        params = {
            "q": query,
            "format": "json",         # Get JSON back
            "no_html": "1",           # Strip HTML tags from results
            "skip_disambig": "1",     # Skip disambiguation pages
        }

        # Use httpx for the HTTP request (sync version for simplicity)
        # In Step 8 we'll make this async
        with httpx.Client(timeout=10.0) as client:
            response = client.get(
                self.DDG_API_URL,
                params=params,
                headers={
                    "User-Agent": "AutonomousAgent/1.0 Research Tool"
                },
            )
            response.raise_for_status()   # Raises error if status != 200
            data = response.json()

        results = []

        # ── Extract Abstract (main summary) ───────────────
        # DuckDuckGo often returns a direct answer/summary
        if data.get("Abstract"):
            results.append({
                "title": data.get("Heading", query),
                "content": data["Abstract"],
                "url": data.get("AbstractURL", ""),
                "source": data.get("AbstractSource", "DuckDuckGo"),
                "type": "abstract",
            })

        # ── Extract Related Topics ─────────────────────────
        # These are related facts and sub-topics
        for topic in data.get("RelatedTopics", [])[:max_results]:
            # RelatedTopics can be nested (groups of topics)
            if isinstance(topic, dict):
                if topic.get("Text"):  # Direct topic
                    results.append({
                        "title": topic.get("Text", "")[:100],
                        "content": topic.get("Text", ""),
                        "url": topic.get("FirstURL", ""),
                        "source": "DuckDuckGo Related",
                        "type": "related_topic",
                    })
                elif topic.get("Topics"):  # Grouped topics
                    for subtopic in topic["Topics"][:2]:
                        if subtopic.get("Text"):
                            results.append({
                                "title": subtopic.get("Text", "")[:100],
                                "content": subtopic.get("Text", ""),
                                "url": subtopic.get("FirstURL", ""),
                                "source": "DuckDuckGo Related",
                                "type": "related_topic",
                            })

        # ── Extract Answer (for direct fact queries) ───────
        # e.g., "capital of France" → "Paris"
        if data.get("Answer"):
            results.insert(0, {    # Insert at front — highest priority
                "title": "Direct Answer",
                "content": data["Answer"],
                "url": "",
                "source": "DuckDuckGo Direct",
                "type": "direct_answer",
            })

        return results[:max_results]

    def _search_fallback(self, query: str) -> List[Dict]:
        """
        Fallback when web search fails or returns nothing.

        Uses the LLM's own knowledge to simulate search results.
        This keeps the pipeline running even without internet access.
        """
        from app.services.llm import llm_service

        logger.info(f"🔄 Using LLM knowledge fallback for: {query}")

        prompt = f"""
You are a knowledge retrieval system. For the query below,
provide 3 factual, informative results as if from a web search.
Each result should cover a different aspect of the topic.

Query: {query}

Respond ONLY with valid JSON array:
[
  {{
    "title": "Result title",
    "content": "Detailed factual content about this aspect...",
    "url": "",
    "source": "LLM Knowledge Base",
    "type": "llm_knowledge"
  }}
]
        """.strip()

        try:
            raw = llm_service.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1024,
            )

            # Clean and parse JSON
            import json, re
            cleaned = re.sub(r"```(?:json)?\s*", "", raw)
            cleaned = re.sub(r"```\s*$", "", cleaned).strip()
            arr_match = re.search(r'\[.*\]', cleaned, re.DOTALL)
            if arr_match:
                return json.loads(arr_match.group())
        except Exception as e:
            logger.error(f"Fallback also failed: {e}")

        # Absolute last resort
        return [{
            "title": f"Information about: {query}",
            "content": f"Unable to retrieve web results for '{query}'. Please try again.",
            "url": "",
            "source": "system",
            "type": "error",
        }]


class LLMKnowledgeTool(BaseTool):
    """
    Uses the LLM's own trained knowledge as a "tool".

    WHY have this as a separate tool?
    - Agent can explicitly CHOOSE to use LLM knowledge vs web search
    - Useful for timeless facts, definitions, explanations
    - No internet needed — always available
    - Much faster than web search
    """

    def __init__(self):
        super().__init__(
            name="llm_knowledge",
            description=(
                "Use AI's built-in knowledge for definitions, explanations, "
                "concepts, history, and general facts that don't change often."
            ),
        )

    def run(self, query: str, **kwargs) -> Dict[str, Any]:
        """Use LLM's knowledge to answer a query directly."""
        from app.services.llm import llm_service

        logger.info(f"🧠 LLM knowledge query | query='{query}'")

        try:
            response = llm_service.simple_query(
                prompt=f"Provide a detailed, factual answer about: {query}",
                system_prompt=(
                    "You are a knowledgeable research assistant. "
                    "Provide accurate, well-structured information. "
                    "Be specific and include key facts, numbers, and examples."
                ),
                temperature=0.3,
            )

            return self._build_result(
                success=True,
                results=[{
                    "title": f"Knowledge: {query[:60]}",
                    "content": response,
                    "url": "",
                    "source": "LLM Knowledge",
                    "type": "llm_knowledge",
                }],
                metadata={"query": query},
            )

        except Exception as e:
            logger.error(f"❌ LLM knowledge tool failed: {e}")
            return self._build_result(
                success=False,
                results=[],
                error=str(e),
            )