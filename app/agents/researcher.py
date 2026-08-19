# app/agents/researcher.py

import json
import re
from typing import Any, Dict, List
from app.memory.cache import research_cache
from loguru import logger

from app.agents.base import BaseAgent
from app.tools.registry import get_tool_registry


# ─────────────────────────────────────────────────────────────────────────────
# System Prompts
# ─────────────────────────────────────────────────────────────────────────────

TOOL_SELECTOR_PROMPT = """
You are a research tool selector. Given a research task and available tools,
choose the BEST tool to use.

Available tools:
{tools}

Respond with ONLY a JSON object:
{{
    "selected_tool": "tool_name",
    "reason": "One sentence why this tool is best for this task"
}}
""".strip()

SYNTHESIZER_PROMPT = """
You are an expert research synthesizer. You receive raw research findings
from multiple sources and synthesize them into a clear, comprehensive answer.

Your synthesis should:
- Combine information from ALL findings
- Eliminate redundancy
- Highlight the most important points
- Be well-structured and easy to read
- Cite what you found (mention sources naturally)
- Flag any contradictions or gaps

Write in a professional but accessible tone.
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Researcher Agent
# ─────────────────────────────────────────────────────────────────────────────

class ResearcherAgent(BaseAgent):
    """
    The Researcher Agent: Second agent in the pipeline.

    Responsibility:
        Execute the research plan by:
        1. Selecting the right tool for each sub-task
        2. Running each tool to gather raw findings
        3. Synthesizing all findings into a coherent answer

    Input:  Planner's output (plan dict)
    Output: {"findings": [...], "synthesis": "...", "sources": [...]}
    """

    def __init__(self):
        super().__init__(
            name="ResearcherAgent",
            description="Executes research tasks using tools and synthesizes findings",
        )
        # Get our toolbox
        self.registry = get_tool_registry()

    # ─────────────────────────────────────────────────────────────────────────
    # Main Method
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        plan = input_data.get("plan", {})
        query = input_data.get("query") or plan.get("original_query", "")
        use_cache = input_data.get("use_cache", True)   # ← NEW

        if not query and not plan:
            return self._build_result(
                success=False, output=None,
                error="ResearcherAgent needs either 'plan' or 'query'",
            )

        self._log_start(query)

        try:
            # ── NEW: Check cache first ────────────────────
            if use_cache:
                cached = research_cache.get(query)
                if cached:
                    research_cache.increment_hits(query)
                    logger.info(f"⚡ Returning cached research for: {query[:50]}")
                    # Return cached result in standard format
                    return self._build_result(
                        success=True,
                        output={**cached["result"], "from_cache": True},
                        metadata={"cache_hit": True},
                    )

            # ── Run research (existing code) ──────────────
            search_queries = self._get_search_queries(plan, query)
            logger.info(f"📋 Research queries: {search_queries}")

            all_findings = []
            for i, search_query in enumerate(search_queries, 1):
                logger.info(f"🔍 Researching [{i}/{len(search_queries)}]: {search_query}")
                tool_name = self._select_tool(search_query, plan)
                tool_result = self.registry.run_tool(tool_name, search_query)

                if tool_result.get("success") and tool_result.get("results"):
                    all_findings.append({
                        "query": search_query,
                        "tool_used": tool_name,
                        "results": tool_result["results"],
                        "result_count": len(tool_result["results"]),
                    })

            if not all_findings:
                logger.warning("⚠️ No findings from tools, using direct LLM")
                synthesis = self._direct_llm_answer(query)
                all_findings = [{
                    "query": query, "tool_used": "llm_direct",
                    "results": [{"content": synthesis, "source": "LLM"}],
                    "result_count": 1,
                }]
            else:
                synthesis = self._synthesize_findings(
                    query=query, plan=plan, findings=all_findings,
                )

            sources = self._extract_sources(all_findings)

            result_output = {
                "query": query,
                "findings": all_findings,
                "synthesis": synthesis,
                "sources": sources,
                "tool_count": len(set(f["tool_used"] for f in all_findings)),
                "finding_count": len(all_findings),
                "from_cache": False,
            }

            # ── NEW: Save to cache ────────────────────────
            if use_cache:
                research_cache.set(
                    query=query,
                    result=result_output,
                    requires_current_info=plan.get("requires_current_info", False),
                )

            self._log_success(f"synthesis={synthesis[:100]}")
            return self._build_result(
                success=True, output=result_output,
                metadata={
                    "search_queries_run": len(search_queries),
                    "total_results": sum(f["result_count"] for f in all_findings),
                    "cache_hit": False,
                },
            )

        except Exception as e:
            self._log_error(str(e))
            return self._build_result(success=False, output=None, error=str(e))

    # ─────────────────────────────────────────────────────────────────────────
    # Private Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _get_search_queries(self, plan: Dict, fallback_query: str) -> List[str]:
        """
        Get the list of queries to research.
        Prefers the planner's search_queries, falls back to sub_tasks or raw query.
        """
        # Best case: Planner gave us optimized search queries
        if plan.get("search_queries"):
            return plan["search_queries"][:4]  # Max 4 searches

        # Good case: Planner gave us sub-tasks
        if plan.get("sub_tasks"):
            return plan["sub_tasks"][:3]

        # Fallback: just use the original query
        return [fallback_query]

    # In app/agents/researcher.py
# REPLACE the _select_tool method with this improved version:

    def _select_tool(self, query: str, plan: Dict) -> str:
        """
        Intelligently select the best tool for each query.

        Uses a two-layer approach:
        1. Rule-based fast path (pattern matching — no LLM cost)
        2. LLM decision for ambiguous cases
        """

        query_lower = query.lower()

        # ── Layer 1: Rule-based fast path ─────────────────
        # These patterns are reliable enough to skip LLM overhead

        # Academic / research paper queries → ArXiv
        arxiv_signals = [
            'paper', 'research', 'arxiv', 'published', 'study',
            'introduced', 'proposed', 'architecture', 'algorithm',
            'benchmark', 'dataset', 'sota', 'state of the art',
        ]
        if any(s in query_lower for s in arxiv_signals):
            return "arxiv_search"

        # Definition / concept / history → Wikipedia
        wiki_signals = [
            'what is', 'what are', 'definition of', 'history of',
            'who invented', 'who is', 'biography', 'origin of',
            'explain the concept', 'background on',
        ]
        if any(s in query_lower for s in wiki_signals):
            return "wikipedia"

        # Simple / fast queries → LLM knowledge
        llm_signals = [
            'define', 'meaning of', 'difference between',
            'compare', 'pros and cons', 'advantages',
        ]
        if any(s in query_lower for s in llm_signals) and not plan.get('requires_current_info'):
            return "llm_knowledge"

        # Current info required → Tavily
        if plan.get("requires_current_info", False):
            return "tavily_search"

        # ── Layer 2: LLM decision for ambiguous cases ─────
        tool_descriptions = self.registry.get_tool_descriptions_for_llm()

        prompt = f"""
You are a research tool selector. Choose the BEST tool for this query.

Query: {query}
Context: {plan.get('strategy', 'research_then_synthesize')}
Needs current info: {plan.get('requires_current_info', False)}

Available tools:
{tool_descriptions}

Rules:
- Prefer tavily_search for most web research
- Use wikipedia for definitions and background
- Use arxiv_search for AI/ML papers and technical research
- Use llm_knowledge only for simple, stable facts
- Never use web_search unless tavily is unavailable

Respond with ONLY JSON:
{{"selected_tool": "tool_name", "reason": "one sentence why"}}
        """.strip()

        try:
            raw = self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=80,
            )

            import json, re
            cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if json_match:
                selection  = json.loads(json_match.group())
                tool_name  = selection.get("selected_tool", "tavily_search")
                reason     = selection.get("reason", "")
                logger.debug(f"🔧 Tool selected: {tool_name} | {reason}")

                # Validate tool exists
                if self.registry.get(tool_name):
                    return tool_name

        except Exception as e:
            logger.warning(f"⚠️  Tool selection LLM failed ({e})")

        # Default: Tavily is best general-purpose tool
        return "tavily_search"

    def _synthesize_findings(
        self,
        query: str,
        plan: Dict,
        findings: List[Dict],
    ) -> str:
        """
        Use the LLM to combine all raw findings into one coherent answer.

        This is where raw search results become a readable, intelligent response.
        """
        # Build a context block from all findings
        findings_text = ""
        for i, finding in enumerate(findings, 1):
            findings_text += f"\n\n--- Research Query {i}: {finding['query']} ---\n"
            for j, result in enumerate(finding["results"][:3], 1):
                findings_text += (
                    f"\nSource {j} ({result.get('source', 'Unknown')}):\n"
                    f"{result.get('content', '')[:500]}\n"
                )

        # The synthesis prompt
        prompt = f"""
Original Question: {query}

Main Goal: {plan.get('main_goal', query)}

Expected Coverage:
{chr(10).join(f"- {task}" for task in plan.get('sub_tasks', [query]))}

Research Findings:
{findings_text}

Now synthesize these findings into a comprehensive, well-structured answer.
Format: {plan.get('output_format', 'structured_report')}
        """.strip()

        synthesis = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=SYNTHESIZER_PROMPT,
            temperature=0.5,
            max_tokens=2048,
        )

        return synthesis

    def _direct_llm_answer(self, query: str) -> str:
        """Final fallback: answer directly from LLM knowledge."""
        return self.llm.simple_query(
            prompt=f"Please provide a comprehensive answer to: {query}",
            system_prompt=(
                "You are a knowledgeable research assistant. "
                "Provide thorough, accurate, well-structured answers."
            ),
            temperature=0.5,
        )

    def _extract_sources(self, findings: List[Dict]) -> List[Dict]:
        """Extract a clean sources list from all findings."""
        sources = []
        seen_urls = set()

        for finding in findings:
            for result in finding.get("results", []):
                url = result.get("url", "")
                # Deduplicate by URL
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({
                        "title": result.get("title", "Unknown")[:100],
                        "url": url,
                        "source": result.get("source", "Unknown"),
                        "type": result.get("type", "web"),
                    })

        return sources


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────

researcher_agent = ResearcherAgent()