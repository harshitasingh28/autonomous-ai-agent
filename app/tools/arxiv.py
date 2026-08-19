# app/tools/arxiv.py

import re
from typing import Any, Dict, List, Optional
from datetime import datetime
from loguru import logger

from app.tools.base import BaseTool


class ArXivTool(BaseTool):
    """
    ArXiv academic paper search — free, no API key required.

    WHY ArXiv?
    - 2+ million academic papers in CS, AI, Physics, Math
    - Cutting-edge research before journal publication
    - Essential for AI/ML topics (transformers, RAG, LLMs, etc.)
    - Free and unlimited

    Best for:
    - "How does X work technically?"
    - "What's the latest research on Y?"
    - AI/ML architecture questions
    - Scientific and mathematical topics
    - "What paper introduced X?" questions
    """

    # ArXiv API endpoint (no key needed)
    API_URL = "http://export.arxiv.org/api/query"

    def __init__(self):
        super().__init__(
            name="arxiv_search",
            description=(
                "Search academic research papers on ArXiv. Use for "
                "cutting-edge AI/ML research, technical papers, scientific topics, "
                "and 'what paper introduced X?' questions."
            ),
        )
        logger.info("✅ ArXiv tool ready")

    def run(self, query: str, max_results: int = 4, **kwargs) -> Dict[str, Any]:
        """
        Search ArXiv for papers matching the query.

        Args:
            query:       Search query (works best with technical terms)
            max_results: Number of papers to return

        Returns:
            Standard tool result with paper summaries
        """
        logger.info(f"📚 ArXiv search | query='{query[:60]}'")

        try:
            import httpx

            # ── Build ArXiv query ──────────────────────────
            # ArXiv supports field-specific search:
            # ti: = title, abs: = abstract, all: = all fields
            search_query = self._build_query(query)

            params = {
                "search_query": search_query,
                "start":        0,
                "max_results":  max_results,
                "sortBy":       "relevance",
                "sortOrder":    "descending",
            }

            # ── Call ArXiv API ─────────────────────────────
            with httpx.Client(timeout=15.0) as client:
                response = client.get(
                    self.API_URL,
                    params  = params,
                    headers = {"User-Agent": "AutonomousAgent/1.0 Research Tool"},
                )
                response.raise_for_status()

            # ── Parse XML response ─────────────────────────
            results = self._parse_atom(response.text)

            if not results:
                logger.warning(f"⚠️  ArXiv: no papers found for '{query}'")
                return self._build_result(
                    success  = True,
                    results  = [],
                    metadata = {"query": query, "result_count": 0},
                )

            logger.success(f"✅ ArXiv | papers={len(results)}")

            return self._build_result(
                success  = True,
                results  = results,
                metadata = {
                    "query":        query,
                    "result_count": len(results),
                    "source":       "arxiv",
                },
            )

        except Exception as e:
            logger.error(f"❌ ArXiv search failed: {e}")
            return self._build_result(
                success=False,
                results=[],
                error=str(e),
            )

    def _build_query(self, query: str) -> str:
        """
        Build an optimized ArXiv search query.

        ArXiv query syntax:
        - all:transformer attention   → search all fields
        - ti:BERT language model      → title only
        - abs:retrieval augmented     → abstract only
        """
        # Clean the query
        clean = query.strip().lower()

        # Remove question words
        clean = re.sub(
            r'^(what is|how does|explain|what are|define|'
            r'describe|tell me about)\s+', '', clean
        )

        # For AI/ML queries, search title + abstract for precision
        # For general queries, search all fields
        ai_keywords = {
            'neural', 'transformer', 'attention', 'bert', 'gpt',
            'llm', 'rag', 'diffusion', 'reinforcement', 'learning',
            'model', 'network', 'ai', 'machine learning', 'deep learning'
        }

        is_ai_query = any(kw in clean for kw in ai_keywords)

        if is_ai_query:
            # Search title and abstract for AI topics
            return f'ti:{clean} OR abs:{clean}'
        else:
            return f'all:{clean}'

    def _parse_atom(self, xml_text: str) -> List[Dict]:
        """
        Parse ArXiv's Atom XML response.

        ArXiv returns XML — we extract the key fields we need.
        Uses regex instead of XML parser to avoid dependencies.
        """
        results = []

        # Split into individual entries
        entries = re.findall(r'<entry>(.*?)</entry>', xml_text, re.DOTALL)

        for entry in entries:
            try:
                # ── Extract fields ─────────────────────────
                title = self._extract_tag(entry, 'title')
                title = re.sub(r'\s+', ' ', title).strip()

                summary = self._extract_tag(entry, 'summary')
                summary = re.sub(r'\s+', ' ', summary).strip()

                arxiv_id = self._extract_tag(entry, 'id')
                url      = arxiv_id if arxiv_id.startswith('http') else f"https://arxiv.org/abs/{arxiv_id}"

                # Published date
                published = self._extract_tag(entry, 'published')
                year = published[:4] if published else "Unknown"

                # Authors
                authors = re.findall(r'<name>(.*?)</name>', entry)
                authors_str = ', '.join(authors[:3])
                if len(authors) > 3:
                    authors_str += f' et al.'

                # Categories (cs.AI, cs.LG, etc.)
                categories = re.findall(r'term="([^"]+)"', entry)
                cats_str = ', '.join(categories[:3])

                if not title or not summary:
                    continue

                results.append({
                    "title":   f"{title} ({year})",
                    "content": (
                        f"Authors: {authors_str}\n"
                        f"Categories: {cats_str}\n\n"
                        f"Abstract: {summary[:600]}"
                    ),
                    "url":     url,
                    "source":  "ArXiv",
                    "type":    "academic_paper",
                    "score":   0.9,
                    "year":    year,
                    "authors": authors_str,
                })

            except Exception as e:
                logger.debug(f"Failed to parse ArXiv entry: {e}")
                continue

        return results

    def _extract_tag(self, text: str, tag: str) -> str:
        """Extract content of an XML tag."""
        match = re.search(rf'<{tag}[^>]*>(.*?)</{tag}>', text, re.DOTALL)
        return match.group(1).strip() if match else ""