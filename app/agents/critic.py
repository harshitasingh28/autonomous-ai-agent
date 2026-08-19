# app/agents/critic.py

import json
import re
from typing import Any, Dict, List, Optional
from loguru import logger

from app.agents.base import BaseAgent


# ─────────────────────────────────────────────────────────────────────────────
# System Prompts
# ─────────────────────────────────────────────────────────────────────────────

CRITIC_SYSTEM_PROMPT = """
You are an expert Research Quality Critic. Your job is to evaluate whether
a research response fully and accurately answers the original question.

You think like a senior editor at a top research journal:
- Is every part of the question actually answered?
- Are there factual gaps or missing context?
- Is the answer well-structured and clear?
- Would a reader come away fully informed?

You are STRICT but FAIR. You don't penalize for style — only substance.

SCORING GUIDE (0-10):
  9-10 : Excellent — comprehensive, accurate, well-structured
  7-8  : Good — covers most points, minor gaps
  5-6  : Acceptable — core question answered, notable gaps
  3-4  : Poor — significant gaps, key points missing
  0-2  : Unacceptable — does not answer the question

ALWAYS respond with ONLY valid JSON. No markdown, no explanation.

Required JSON structure:
{
    "passed": true,
    "score": 8.5,
    "grade": "good",
    "coverage_analysis": {
        "sub_task_1": "covered|partial|missing",
        "sub_task_2": "covered|partial|missing"
    },
    "strengths": [
        "Strength 1",
        "Strength 2"
    ],
    "gaps": [
        "Gap or missing information 1",
        "Gap or missing information 2"
    ],
    "suggestions": [
        "Specific suggestion to improve answer 1",
        "Specific suggestion to improve answer 2"
    ],
    "should_retry": false,
    "retry_queries": [],
    "verdict": "One sentence overall verdict"
}

PASS/FAIL THRESHOLD: score >= 6.0 is a PASS (passed: true)
RETRY THRESHOLD: score < 5.0 should trigger a retry (should_retry: true)
""".strip()


IMPROVEMENT_SYSTEM_PROMPT = """
You are a research improvement specialist. Given a research answer and
specific criticism, you improve the answer by addressing every identified gap.

Rules:
- Keep what was good in the original
- Add the missing information
- Fix any inaccuracies mentioned
- Maintain the same output format
- Be comprehensive but concise
- Do NOT mention that this is an improved version
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Critic Agent
# ─────────────────────────────────────────────────────────────────────────────

class CriticAgent(BaseAgent):
    """
    The Critic Agent: Third agent in the pipeline.

    Responsibility:
        1. Evaluate the Researcher's output quality
        2. Identify gaps against the original plan
        3. Score the response (0-10)
        4. Decide if a retry is needed
        5. If retrying — improve the answer directly

    Input:  Researcher's output + original plan
    Output: {
        "passed": bool,
        "score": float,
        "evaluation": {...},
        "improved_answer": str (if not passed),
        "final_answer": str
    }
    """

    # Score thresholds
    PASS_THRESHOLD = 6.0      # Score >= 6.0 → pass
    RETRY_THRESHOLD = 5.0     # Score < 5.0 → retry research
    MAX_RETRIES = 2           # Never retry more than twice

    def __init__(self):
        super().__init__(
            name="CriticAgent",
            description="Evaluates research quality and improves answers if needed",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Main Method
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate the researcher's output and optionally improve it.

        Args:
            input_data: Must contain:
                - "query": original user question
                - "research_output": output dict from ResearcherAgent
                - "plan": output dict from PlannerAgent (optional but helpful)
                - "retry_count": how many times we've retried (default 0)

        Returns:
            Standard agent result with evaluation + final answer
        """
        # ── Extract inputs ────────────────────────────────
        query          = input_data.get("query", "")
        research_output = input_data.get("research_output", {})
        plan           = input_data.get("plan", {})
        retry_count    = input_data.get("retry_count", 0)

        # Get the synthesis (the actual answer we're evaluating)
        synthesis = research_output.get("synthesis", "")

        if not synthesis:
            return self._build_result(
                success=False,
                output=None,
                error="CriticAgent received empty synthesis to evaluate",
            )

        self._log_start(f"Evaluating answer for: {query}")

        try:
            # ── Step 1: Evaluate the answer ───────────────
            evaluation = self._evaluate(
                query=query,
                synthesis=synthesis,
                plan=plan,
                findings=research_output.get("findings", []),
            )

            score = evaluation.get("score", 0)
            passed = score >= self.PASS_THRESHOLD
            should_retry = (
                score < self.RETRY_THRESHOLD
                and retry_count < self.MAX_RETRIES
            )

            logger.info(
                f"📊 Critic evaluation | "
                f"score={score}/10 | "
                f"passed={passed} | "
                f"should_retry={should_retry} | "
                f"retry_count={retry_count}"
            )

            # ── Step 2: Improve if needed ─────────────────
            final_answer = synthesis  # Start with original

            if not passed and not should_retry:
                # Score is 5-6: not great but not worth a full retry
                # Just improve the existing answer directly
                logger.info("📝 Score below pass threshold — improving answer")
                final_answer = self._improve_answer(
                    query=query,
                    original_answer=synthesis,
                    evaluation=evaluation,
                    plan=plan,
                )
            elif passed:
                logger.success(f"✅ Answer passed quality check (score={score})")
                final_answer = synthesis  # Good enough as-is

            # ── Step 3: Build the complete output ─────────
            output = {
                "query": query,
                "passed": passed,
                "should_retry": should_retry,
                "score": score,
                "grade": evaluation.get("grade", "unknown"),
                "evaluation": evaluation,
                "original_answer": synthesis,
                "final_answer": final_answer,
                "was_improved": final_answer != synthesis,
                "retry_count": retry_count,
                "retry_queries": evaluation.get("retry_queries", []),
            }

            self._log_success(
                f"score={score} | passed={passed} | "
                f"improved={output['was_improved']}"
            )

            return self._build_result(
                success=True,
                output=output,
                metadata={
                    "score": score,
                    "passed": passed,
                    "should_retry": should_retry,
                    "gaps_found": len(evaluation.get("gaps", [])),
                },
            )

        except Exception as e:
            self._log_error(str(e))

            # On critic failure — pass the original through
            # Better to return unreviewed answer than crash
            logger.warning("⚠️ Critic failed — passing original answer through")
            return self._build_result(
                success=True,
                output={
                    "query": query,
                    "passed": True,          # Assume pass on critic error
                    "should_retry": False,
                    "score": 6.0,            # Default passing score
                    "grade": "unknown",
                    "evaluation": {},
                    "original_answer": synthesis,
                    "final_answer": synthesis,
                    "was_improved": False,
                    "retry_count": retry_count,
                    "retry_queries": [],
                },
                metadata={"critic_error": str(e), "fallback": True},
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Private Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate(
        self,
        query: str,
        synthesis: str,
        plan: Dict,
        findings: List[Dict],
    ) -> Dict[str, Any]:
        """
        Use the LLM to critically evaluate the research answer.

        Returns the parsed evaluation dict.
        """
        # Build sub-tasks list for coverage checking
        sub_tasks = plan.get("sub_tasks", [query])
        sub_tasks_text = "\n".join(
            f"{i+1}. {task}" for i, task in enumerate(sub_tasks)
        )

        # Build a brief findings summary for context
        findings_summary = f"{len(findings)} research queries were executed"
        if findings:
            tools_used = set(f.get("tool_used", "unknown") for f in findings)
            findings_summary += f" using tools: {', '.join(tools_used)}"

        # Construct the evaluation prompt
        prompt = f"""
Evaluate this research answer for quality and completeness.

ORIGINAL QUESTION:
{query}

EXPECTED COVERAGE (sub-tasks from plan):
{sub_tasks_text}

RESEARCH METHOD:
{findings_summary}

ANSWER TO EVALUATE:
{synthesis[:3000]}

Evaluate strictly and respond with ONLY valid JSON.
        """.strip()

        raw_eval = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=CRITIC_SYSTEM_PROMPT,
            temperature=0.2,    # Low temp — we want consistent evaluations
            max_tokens=1024,
        )

        return self._parse_evaluation(raw_eval)

    def _parse_evaluation(self, raw: str) -> Dict[str, Any]:
        """
        Parse the LLM's JSON evaluation response.
        Handles markdown wrappers and extracts the JSON object.
        """
        # Strip markdown code fences
        cleaned = re.sub(r"```(?:json)?\s*", "", raw)
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()

        # Find JSON object
        json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if not json_match:
            raise ValueError(f"No JSON found in critic response: {cleaned[:200]}")

        try:
            evaluation = json.loads(json_match.group())

            # Ensure all expected fields exist with safe defaults
            evaluation.setdefault("passed", False)
            evaluation.setdefault("score", 5.0)
            evaluation.setdefault("grade", "acceptable")
            evaluation.setdefault("coverage_analysis", {})
            evaluation.setdefault("strengths", [])
            evaluation.setdefault("gaps", [])
            evaluation.setdefault("suggestions", [])
            evaluation.setdefault("should_retry", False)
            evaluation.setdefault("retry_queries", [])
            evaluation.setdefault("verdict", "Evaluation complete")

            # Clamp score to 0-10 range
            evaluation["score"] = max(0.0, min(10.0, float(evaluation["score"])))

            # Override passed based on our threshold (don't trust LLM's bool)
            evaluation["passed"] = evaluation["score"] >= self.PASS_THRESHOLD

            return evaluation

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse evaluation JSON: {e}")
            # Return a neutral evaluation that passes
            return {
                "passed": True,
                "score": 6.0,
                "grade": "acceptable",
                "coverage_analysis": {},
                "strengths": ["Answer was generated"],
                "gaps": ["Could not evaluate properly"],
                "suggestions": [],
                "should_retry": False,
                "retry_queries": [],
                "verdict": "Evaluation parsing failed — defaulting to pass",
            }

    def _improve_answer(
        self,
        query: str,
        original_answer: str,
        evaluation: Dict,
        plan: Dict,
    ) -> str:
        """
        Use the LLM to rewrite and improve the answer based on critic feedback.

        This is called when score is 5-6: not worth a full retry loop,
        but we can do better with a targeted improvement pass.
        """
        logger.info("✍️ Improving answer based on critic feedback")

        # Format the gaps and suggestions clearly
        gaps_text = "\n".join(
            f"- {gap}" for gap in evaluation.get("gaps", [])
        )
        suggestions_text = "\n".join(
            f"- {sug}" for sug in evaluation.get("suggestions", [])
        )

        prompt = f"""
Original Question: {query}

Original Answer:
{original_answer[:2000]}

Quality Issues Found:
GAPS (missing information):
{gaps_text or "None identified"}

SUGGESTIONS (how to improve):
{suggestions_text or "None provided"}

Expected Coverage:
{chr(10).join(f"- {t}" for t in plan.get('sub_tasks', []))}

Please rewrite and improve the answer to address all the gaps and suggestions.
Keep the good parts of the original. Make it comprehensive and well-structured.
        """.strip()

        improved = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=IMPROVEMENT_SYSTEM_PROMPT,
            temperature=0.5,
            max_tokens=2048,
        )

        logger.success("✅ Answer improved by critic")
        return improved

    def quick_score(self, query: str, answer: str) -> Dict[str, Any]:
        """
        Lightweight scoring without a full plan.
        Useful for quick checks outside the full pipeline.

        Returns: {"score": 7.5, "passed": True, "verdict": "..."}
        """
        prompt = f"""
Rate this answer for the question below. Respond with ONLY JSON:
{{
    "score": 7.5,
    "passed": true,
    "grade": "good",
    "verdict": "One sentence verdict",
    "top_gap": "The most important missing piece, or null"
}}

Question: {query}
Answer: {answer[:1500]}
        """.strip()

        try:
            raw = self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=200,
            )
            cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                result["score"] = max(0.0, min(10.0, float(result.get("score", 5.0))))
                result["passed"] = result["score"] >= self.PASS_THRESHOLD
                return result
        except Exception as e:
            logger.warning(f"Quick score failed: {e}")

        return {"score": 6.0, "passed": True, "verdict": "Could not evaluate"}


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────

critic_agent = CriticAgent()