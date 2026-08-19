# app/tools/wikipedia.py

import re
from typing import Any, Dict, List, Optional
from loguru import logger

from app.tools.base import BaseTool


class WikipediaTool(BaseTool):
    """
    Wikipedia search tool — free, no API key required.

    WHY Wikipedia?
    - Encyclopedic depth that web search snippets lack
    - Structured, reliable, human-verified content
    - Perfect for definitions, history, concepts, people, places
    - Free and unlimited — no API key needed
    - Great complement to Tavily (Tavily = current, Wikipedia = deep)

    Best for:
    - "What is X?" questions
    - Historical background
    - Scientific concepts and definitions
    - Biographical information
    - Technical explanations needing depth
    """

    def __init__(self):
        super().__init__(
            name="wikipedia",
            description=(
                "Deep encyclopedic knowledge — definitions, history, concepts, "
                "science, biographies. Use for background knowledge, "
                "'what is X?' questions, and topics needing depth over recency."
            ),
        )
        self._wiki = None
        self._init_client()

    def _init_client(self):
        """Initialize Wikipedia API client."""
        try:
            import wikipediaapi
            # User-Agent is required by Wikipedia's API policy
            self._wiki = wikipediaapi.Wikipedia(
                language   = "en",
                user_agent = "AutonomousAgent/1.0 (Research Tool; contact@example.com)",
            )
            logger.info("✅ Wikipedia tool ready")
        except ImportError:
            logger.warning("⚠️  wikipedia-api not installed. Run: pip install wikipedia-api")
        except Exception as e:
            logger.warning(f"⚠️  Wikipedia init failed: {e}")

    def run(self, query: str, max_sections: int = 4, **kwargs) -> Dict[str, Any]:
        """
        Search Wikipedia for the given query.

        Strategy:
        1. Try exact page match
        2. If not found, search for similar pages
        3. Extract the most relevant sections

        Args:
            query:        Search term
            max_sections: How many sections to include

        Returns:
            Standard tool result with Wikipedia content
        """
        if not self._wiki:
            return self._build_result(
                success=False,
                results=[],
                error="Wikipedia tool not initialized",
            )

        logger.info(f"📖 Wikipedia search | query='{query[:60]}'")

        try:
            # ── Strategy 1: Direct page lookup ────────────
            results = self._fetch_page(query, max_sections)

            # ── Strategy 2: Try simplified query ──────────
            if not results:
                simplified = self._simplify_query(query)
                if simplified != query:
                    logger.debug(f"🔄 Trying simplified: '{simplified}'")
                    results = self._fetch_page(simplified, max_sections)

            # ── Strategy 3: LLM fallback ──────────────────
            if not results:
                logger.warning(f"⚠️  Wikipedia: no page found for '{query}'")
                results = self._llm_fallback(query)

            logger.success(f"✅ Wikipedia | results={len(results)}")

            return self._build_result(
                success  = True,
                results  = results,
                metadata = {
                    "query":        query,
                    "result_count": len(results),
                    "source":       "wikipedia",
                },
            )

        except Exception as e:
            logger.error(f"❌ Wikipedia search failed: {e}")
            return self._build_result(
                success=False,
                results=[],
                error=str(e),
            )

    def _fetch_page(self, query: str, max_sections: int) -> List[Dict]:
        """
        Fetch a Wikipedia page and extract key sections.

        Returns list of result dicts (one per section).
        """
        page = self._wiki.page(query)

        if not page.exists():
            return []

        results = []

        # ── Summary (always included first) ───────────────
        if page.summary:
            results.append({
                "title":   f"{page.title} — Overview",
                "content": page.summary[:1000],
                "url":     page.fullurl,
                "source":  "Wikipedia",
                "type":    "wiki_summary",
                "score":   1.0,
            })

        # ── Top sections ──────────────────────────────────
        section_count = 0
        for section in page.sections:
            if section_count >= max_sections - 1:
                break

            # Skip empty or navigation sections
            if not section.text or len(section.text) < 100:
                continue
            if section.title.lower() in {
                "see also", "references", "external links",
                "notes", "bibliography", "further reading"
            }:
                continue

            results.append({
                "title":   f"{page.title} — {section.title}",
                "content": section.text[:800],
                "url":     f"{page.fullurl}#{section.title.replace(' ', '_')}",
                "source":  "Wikipedia",
                "type":    "wiki_section",
                "score":   0.8,
            })
            section_count += 1

        return results

    def _simplify_query(self, query: str) -> str:
        """
        Simplify a complex query for better Wikipedia lookup.

        "How does the transformer architecture work in NLP?"
        → "Transformer (machine learning)"
        """
        # Remove question words and common phrases
        query = re.sub(
            r'^(what is|what are|how does|how do|explain|define|'
            r'describe|tell me about|what was|who is|who are)\s+',
            '', query.lower()
        )
        # Take first 5 words (Wikipedia titles are short)
        words = query.split()[:5]
        return ' '.join(words).strip().title()

    def _llm_fallback(self, query: str) -> List[Dict]:
        """Use LLM knowledge when Wikipedia page not found."""
        from app.services.llm import llm_service
        try:
            response = llm_service.simple_query(
                prompt=(
                    f"Provide an encyclopedic explanation of: {query}\n"
                    f"Include: definition, key concepts, and important context."
                ),
                system_prompt=(
                    "You are an encyclopedic knowledge base. "
                    "Provide accurate, structured, factual information."
                ),
                temperature=0.2,
            )
            return [{
                "title":   f"Knowledge: {query[:80]}",
                "content": response,
                "url":     "",
                "source":  "LLM Knowledge",
                "type":    "llm_knowledge",
                "score":   0.5,
            }]
        except Exception:
            return []