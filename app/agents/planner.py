# app/agents/planner.py

import json
import re
from typing import Any, Dict, Optional
from loguru import logger

from app.agents.base import BaseAgent


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt — The Planner's "Personality & Instructions"
# ─────────────────────────────────────────────────────────────────────────────

PLANNER_SYSTEM_PROMPT = """
You are an expert Research Planner AI. Your job is to analyze a user's query
and create a structured, actionable research plan.

You think like a senior consultant breaking down a complex project:
- Identify WHAT needs to be answered
- Break it into clear, specific sub-tasks
- Determine the right research STRATEGY
- Estimate the COMPLEXITY

ALWAYS respond with ONLY valid JSON. No markdown, no explanation, just JSON.

Your response must follow this EXACT structure:
{
    "main_goal": "One clear sentence describing what we want to achieve",
    "sub_tasks": [
        "Specific, actionable research task 1",
        "Specific, actionable research task 2",
        "Specific, actionable research task 3"
    ],
    "complexity": "low|medium|high",
    "strategy": "direct_answer|research_then_synthesize|multi_step_analysis",
    "key_concepts": ["concept1", "concept2"],
    "estimated_steps": 3,
    "requires_current_info": true,
    "output_format": "paragraph|bullet_points|structured_report"
}

STRATEGY GUIDE:
- direct_answer: Simple factual questions (e.g., "What is Python?")
- research_then_synthesize: Questions needing research + summarization
- multi_step_analysis: Complex questions requiring deep analysis

COMPLEXITY GUIDE:
- low: Single-concept questions, clear answers
- medium: Multi-concept questions, needs some research
- high: Complex analysis, comparisons, cutting-edge topics
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Planner Agent
# ─────────────────────────────────────────────────────────────────────────────

class PlannerAgent(BaseAgent):
    """
    The Planner Agent: First agent in the pipeline.

    Responsibility:
        Convert a raw user query into a structured research plan.

    Input:  {"query": "What is quantum computing?"}
    Output: {"plan": {...}, "sub_tasks": [...], "strategy": "..."}
    """

    def __init__(self):
        super().__init__(
            name="PlannerAgent",
            description="Analyzes queries and creates structured research plans",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Main Method
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a research plan for the given query.

        Args:
            input_data: Must contain "query" key with the user's question

        Returns:
            Standard agent result dict with "plan" in the output field
        """
        # ── Extract the query ─────────────────────────────
        query = input_data.get("query", "").strip()

        if not query:
            return self._build_result(
                success=False,
                output=None,
                error="No query provided to PlannerAgent",
            )

        self._log_start(query)

        try:
            # ── Step 1: Generate the plan via LLM ─────────
            raw_plan = self._generate_plan(query)

            # ── Step 2: Parse and validate the JSON ───────
            plan = self._parse_plan(raw_plan)

            # ── Step 3: Enrich the plan with metadata ─────
            enriched_plan = self._enrich_plan(plan, query)

            self._log_success(f"Plan created | sub_tasks={len(plan.get('sub_tasks', []))}")

            return self._build_result(
                success=True,
                output=enriched_plan,
                metadata={
                    "query_length": len(query),
                    "sub_task_count": len(enriched_plan.get("sub_tasks", [])),
                    "complexity": enriched_plan.get("complexity", "unknown"),
                    "strategy": enriched_plan.get("strategy", "unknown"),
                },
            )

        except Exception as e:
            self._log_error(str(e))

            # Fallback: if JSON parsing fails, create a basic plan
            # so the pipeline can still continue
            fallback_plan = self._create_fallback_plan(query)
            logger.warning(f"⚠️ Using fallback plan for query: {query[:50]}...")

            return self._build_result(
                success=True,         # Still "success" — we have a plan
                output=fallback_plan,
                metadata={"fallback": True, "error": str(e)},
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Private Helper Methods
    # ─────────────────────────────────────────────────────────────────────────

    def _generate_plan(self, query: str) -> str:
        """
        Ask the LLM to generate a research plan as JSON.

        We use structured_query() to get consistent JSON output.
        Temperature is low (0.3) for consistent, predictable plans.
        """
        prompt = f"""
Analyze this research query and create a detailed research plan:

QUERY: {query}

Remember: Respond with ONLY valid JSON. No extra text.
        """.strip()

        # Use structured_query for consistent JSON output
        # Low temperature = predictable, structured responses
        response = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=PLANNER_SYSTEM_PROMPT,
            temperature=0.3,    # Low = more deterministic/consistent
            max_tokens=1024,
        )

        logger.debug(f"📋 Raw plan from LLM:\n{response}")
        return response

    def _parse_plan(self, raw_plan: str) -> Dict[str, Any]:
        """
        Parse the LLM's JSON response into a Python dict.

        LLMs sometimes wrap JSON in markdown code blocks like:
```json
            {...}
```
        We strip that out before parsing.
        """
        # Remove markdown code block wrappers if present
        # Pattern: ```json ... ``` or ``` ... ```
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_plan)
        cleaned = re.sub(r"```\s*$", "", cleaned)
        cleaned = cleaned.strip()

        # Find the JSON object — look for { ... }
        # This handles cases where the LLM adds text before/after the JSON
        json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if json_match:
            cleaned = json_match.group()

        try:
            plan = json.loads(cleaned)
            logger.debug(f"✅ Plan parsed successfully")
            return plan
        except json.JSONDecodeError as e:
            logger.error(f"❌ JSON parse error: {e}\nRaw: {cleaned[:200]}")
            raise ValueError(f"Failed to parse LLM plan as JSON: {e}")

    def _enrich_plan(
        self, plan: Dict[str, Any], original_query: str
    ) -> Dict[str, Any]:
        """
        Add extra fields to the plan for downstream agents.

        The Researcher needs to know WHAT to search for.
        The Critic needs to know WHAT was supposed to be covered.
        """
        # Ensure all required fields exist with defaults if LLM missed them
        enriched = {
            "original_query": original_query,
            "main_goal": plan.get("main_goal", original_query),
            "sub_tasks": plan.get("sub_tasks", [original_query]),
            "complexity": plan.get("complexity", "medium"),
            "strategy": plan.get("strategy", "research_then_synthesize"),
            "key_concepts": plan.get("key_concepts", []),
            "estimated_steps": plan.get("estimated_steps", 3),
            "requires_current_info": plan.get("requires_current_info", False),
            "output_format": plan.get("output_format", "structured_report"),

            # These fields are added BY US, not by the LLM
            "planner_version": "1.0",
            "search_queries": self._generate_search_queries(plan),
        }

        return enriched

    def _generate_search_queries(self, plan: Dict[str, Any]) -> list:
        """
        Convert sub-tasks into optimized search query strings.

        Sub-task: "Explain how quantum computing differs from classical computing"
        Search query: "quantum computing vs classical computing differences"

        These will be used by the Researcher Agent in Step 4.
        """
        sub_tasks = plan.get("sub_tasks", [])
        key_concepts = plan.get("key_concepts", [])

        search_queries = []

        # Create a search query for each sub-task
        for task in sub_tasks[:4]:  # Limit to 4 searches max
            # Trim the task to a concise search query
            # (LLMs write tasks as sentences, search engines prefer keywords)
            query = task.strip()
            if len(query) > 100:
                # Truncate and clean up
                query = query[:100].rsplit(' ', 1)[0]
            search_queries.append(query)

        # Add concept-based queries if we have room
        if key_concepts and len(search_queries) < 3:
            concept_query = " ".join(key_concepts[:3])
            search_queries.append(concept_query)

        return search_queries

    def _create_fallback_plan(self, query: str) -> Dict[str, Any]:
        """
        If JSON parsing fails completely, create a minimal valid plan.
        This ensures the pipeline never crashes due to planner failure.

        This is called 'graceful degradation' — fail safely.
        """
        return {
            "original_query": query,
            "main_goal": f"Research and answer: {query}",
            "sub_tasks": [
                f"Find key information about: {query}",
                f"Analyze and summarize findings for: {query}",
                f"Provide a comprehensive answer to: {query}",
            ],
            "complexity": "medium",
            "strategy": "research_then_synthesize",
            "key_concepts": [],
            "estimated_steps": 3,
            "requires_current_info": False,
            "output_format": "structured_report",
            "search_queries": [query],
            "planner_version": "1.0",
            "fallback": True,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton (same pattern as LLM service)
# ─────────────────────────────────────────────────────────────────────────────

planner_agent = PlannerAgent()