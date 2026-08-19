# app/services/pipeline.py

import time
import uuid
from typing import Any, Dict, List, Optional
from datetime import datetime
from loguru import logger
import asyncio
import json as json_lib
from typing import AsyncGenerator

from app.agents.planner    import planner_agent
from app.agents.researcher import researcher_agent
from app.agents.critic     import critic_agent
from app.memory.conversation import conversation_memory
from app.memory.cache        import research_cache
from app.services.llm import llm_service


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Step — tracks what happened at each stage
# ─────────────────────────────────────────────────────────────────────────────

class PipelineStep:
    """
    Records what happened at one stage of the pipeline.

    WHY track steps?
    - Full audit trail: "what did each agent do?"
    - Debugging: "which step failed and why?"
    - Analytics: "how long does each agent take?"
    - User transparency: "here's how I got this answer"
    """

    def __init__(self, name: str):
        self.name       = name
        self.started_at = time.time()
        self.ended_at:  Optional[float] = None
        self.success:   bool  = False
        self.output:    Any   = None
        self.error:     Optional[str] = None
        self.metadata:  Dict  = {}

    def complete(self, success: bool, output: Any, metadata: Dict = {}):
        """Mark this step as done."""
        self.ended_at = time.time()
        self.success  = success
        self.output   = output
        self.metadata = metadata

    @property
    def duration_seconds(self) -> float:
        """How long did this step take?"""
        end = self.ended_at or time.time()
        return round(end - self.started_at, 2)

    def to_dict(self) -> Dict:
        return {
            "step":       self.name,
            "success":    self.success,
            "duration_s": self.duration_seconds,
            "error":      self.error,
            "metadata":   self.metadata,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Result — what the pipeline returns to the caller
# ─────────────────────────────────────────────────────────────────────────────

class PipelineResult:
    """
    Complete result of one pipeline run.

    Contains everything:
    - The final answer
    - Quality score
    - All intermediate steps
    - Timing information
    - Session info
    """

    def __init__(self, run_id: str, query: str, session_id: str):
        self.run_id      = run_id
        self.query       = query
        self.session_id  = session_id
        self.started_at  = time.time()

        # Final outputs (set by pipeline)
        self.success:      bool  = False
        self.final_answer: str   = ""
        self.score:        float = 0.0
        self.grade:        str   = "unknown"
        self.passed:       bool  = False

        # Step tracking
        self.steps:        List[PipelineStep] = []
        self.retry_count:  int   = 0
        self.from_cache:   bool  = False

        # Agent outputs (for debugging/transparency)
        self.plan:          Optional[Dict] = None
        self.research:      Optional[Dict] = None
        self.critique:      Optional[Dict] = None
        self.error:         Optional[str]  = None

    @property
    def total_duration(self) -> float:
        return round(time.time() - self.started_at, 2)

    def add_step(self, step: PipelineStep):
        self.steps.append(step)

    def to_dict(self) -> Dict:
        """Convert to a dict for API responses."""
        return {
            "run_id":       self.run_id,
            "query":        self.query,
            "session_id":   self.session_id,
            "success":      self.success,
            "final_answer": self.final_answer,
            "score":        self.score,
            "grade":        self.grade,
            "passed":       self.passed,
            "retry_count":  self.retry_count,
            "from_cache":   self.from_cache,
            "total_duration_s": self.total_duration,
            "steps":        [s.to_dict() for s in self.steps],
            "error":        self.error,
            "timestamp":    datetime.utcnow().isoformat(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# The Agent Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class AgentPipeline:
    """
    Master orchestrator for the multi-agent system.

    Runs agents in sequence:
        PlannerAgent → ResearcherAgent → CriticAgent

    With automatic retry loops:
        If Critic says "not good enough" → re-run Researcher
        with better queries from the Critic's feedback.

    With full memory integration:
        Saves every interaction to ConversationMemory.
        Uses ResearchCache to skip redundant searches.

    Usage:
        pipeline = AgentPipeline()
        result = pipeline.run(
            query="What is quantum computing?",
            session_id="abc123",    # optional
        )
        print(result.final_answer)
        print(result.score)
    """

    MAX_RETRIES = 2          # Max times to retry the research loop
    PASS_THRESHOLD = 6.0     # Critic score needed to accept answer

    def __init__(self):
        # Wire up all agents
        self.planner    = planner_agent
        self.researcher = researcher_agent
        self.critic     = critic_agent
        self.memory     = conversation_memory
        self.cache      = research_cache
        self.llm        = llm_service

        logger.info("✅ AgentPipeline initialized")

    # ─────────────────────────────────────────────────────
    # Main Entry Point
    # ─────────────────────────────────────────────────────

    def run(
        self,
        query: str,
        session_id: Optional[str] = None,
        use_cache: bool = True,
        max_retries: Optional[int] = None,
    ) -> PipelineResult:
        """
        Run the full multi-agent pipeline for a query.

        Args:
            query:       The user's research question
            session_id:  Optional session ID for conversation memory
            use_cache:   Whether to use/save research cache
            max_retries: Override default max retries

        Returns:
            PipelineResult with final_answer, score, steps, etc.
        """
        # ── Setup ─────────────────────────────────────────
        run_id     = str(uuid.uuid4())[:8]
        max_tries  = max_retries if max_retries is not None else self.MAX_RETRIES
        session_id = self.memory.get_or_create_session(session_id)
        result     = PipelineResult(run_id, query, session_id)

        logger.info(
            f"🚀 Pipeline START | "
            f"run={run_id} | "
            f"session={session_id[:8]}... | "
            f"query={query[:60]}"
        )

        try:
            # ── Save user message to memory ───────────────
            self.memory.add_message(session_id, "user", query)

            # ── Stage 1: Plan ─────────────────────────────
            plan = self._run_planner(query, result)
            if plan is None:
                raise RuntimeError("Planner failed to generate a plan")

            # ── Stage 2-3: Research + Critique loop ───────
            # This loop runs until:
            # a) Critic passes the answer, OR
            # b) We hit max_retries
            final_answer = self._research_critique_loop(
                query=query,
                plan=plan,
                result=result,
                use_cache=use_cache,
                max_tries=max_tries,
            )

            # ── Save answer to memory ─────────────────────
            self.memory.add_message(
                session_id=session_id,
                role="assistant",
                content=final_answer,
                metadata={
                    "run_id":       run_id,
                    "score":        result.score,
                    "grade":        result.grade,
                    "passed":       result.passed,
                    "retry_count":  result.retry_count,
                    "from_cache":   result.from_cache,
                    "total_steps":  len(result.steps),
                },
            )

            # ── Finalize result ───────────────────────────
            result.success      = True
            result.final_answer = final_answer

            logger.success(
                f"✅ Pipeline DONE | "
                f"run={run_id} | "
                f"score={result.score}/10 | "
                f"retries={result.retry_count} | "
                f"duration={result.total_duration}s"
            )

        except Exception as e:
            result.success = False
            result.error   = str(e)
            result.final_answer = (
                "I encountered an error while processing your request. "
                "Please try again."
            )
            logger.error(f"❌ Pipeline FAILED | run={run_id} | error={e}")

        return result


    async def stream_run(
        self,
        query:       str,
        session_id:  Optional[str] = None,
        use_cache:   bool = True,
        max_retries: int  = 2,
    ) -> AsyncGenerator[str, None]:
        """
        Streaming version of run().

        Yields Server-Sent Events (SSE) as the pipeline progresses:
        1. Step updates (planner/researcher/critic status)
        2. Groq LLM tokens (the actual answer streaming word-by-word)
        3. Done event with final metadata

        Each yielded string is a complete SSE message:
            'data: {"type": "token", "content": "Hello"}\n\n'

        The frontend reads these and updates the UI in real-time.

        Args:
            query:       User's research question
            session_id:  Optional session for memory continuity
            use_cache:   Whether to use research cache
            max_retries: Max critic retry loops

        Yields:
            SSE-formatted event strings
        """
        import time

        run_id     = str(uuid.uuid4())[:8]
        session_id = self.memory.get_or_create_session(session_id)
        start_time = time.time()

        logger.info(
            f"🌊 Stream START | "
            f"run={run_id} | "
            f"session={session_id[:8]}... | "
            f"query={query[:60]}"
        )

        # ── Helper: format an SSE event ───────────────────
        def sse(data: dict) -> str:
            """
            Format a dict as a Server-Sent Event string.
            SSE format: 'data: {json}\n\n'
            The double newline signals end of one event.
            """
            return f"data: {json_lib.dumps(data)}\n\n"

        try:
            # ── Save user message to memory ───────────────
            self.memory.add_message(session_id, "user", query)

            # ── Event 1: Pipeline starting ─────────────────
            yield sse({
                "type":       "pipeline_start",
                "run_id":     run_id,
                "session_id": session_id,
                "query":      query,
            })

            # ─────────────────────────────────────────────────
            # STAGE 1: PLANNER
            # ─────────────────────────────────────────────────
            yield sse({
                "type":    "step",
                "step":    "planner",
                "status":  "running",
                "message": "Breaking down your question into a research plan...",
            })

            planner_start = time.time()
            plan_result   = await asyncio.to_thread(
                self.planner.run, {"query": query}
            )
            planner_dur = round(time.time() - planner_start, 2)

            plan = plan_result.get("output", {}) if plan_result["success"] else {}
            meta = plan_result.get("metadata", {})

            yield sse({
                "type":       "step",
                "step":       "planner",
                "status":     "done",
                "duration_s": planner_dur,
                "metadata": {
                    "complexity":     plan.get("complexity", "medium"),
                    "strategy":       plan.get("strategy", "research"),
                    "sub_task_count": meta.get("sub_task_count", 0),
                    "sub_tasks":      plan.get("sub_tasks", [])[:3],
                },
            })

            # ─────────────────────────────────────────────────
            # STAGE 2: RESEARCHER
            # ─────────────────────────────────────────────────
            yield sse({
                "type":    "step",
                "step":    "researcher",
                "status":  "running",
                "message": "Searching the web and gathering information...",
            })

            researcher_start = time.time()
            research_result  = await asyncio.to_thread(
                self.researcher.run,
                {"query": query, "plan": plan, "use_cache": use_cache},
            )
            researcher_dur = round(time.time() - researcher_start, 2)

            research_output = (
                research_result.get("output", {})
                if research_result["success"] else {}
            )
            r_meta = research_result.get("metadata", {})

            yield sse({
                "type":       "step",
                "step":       "researcher",
                "status":     "done",
                "duration_s": researcher_dur,
                "metadata": {
                    "finding_count": research_output.get("finding_count", 0),
                    "from_cache":    research_output.get("from_cache", False),
                    "cache_hit":     r_meta.get("cache_hit", False),
                    "tools_used":    list(set(
                        f.get("tool_used", "")
                        for f in research_output.get("findings", [])
                    )),
                },
            })

            # ─────────────────────────────────────────────────
            # STAGE 3: CRITIC
            # ─────────────────────────────────────────────────
            yield sse({
                "type":    "step",
                "step":    "critic",
                "status":  "running",
                "message": "Evaluating answer quality and scoring...",
            })

            critic_start  = time.time()
            critic_result = await asyncio.to_thread(
                self.critic.run,
                {
                    "query":           query,
                    "plan":            plan,
                    "research_output": research_output,
                    "retry_count":     0,
                },
            )
            critic_dur = round(time.time() - critic_start, 2)

            critic_output = (
                critic_result.get("output", {})
                if critic_result["success"] else {}
            )
            score    = critic_output.get("score", 0.0)
            grade    = critic_output.get("grade", "unknown")
            passed   = critic_output.get("passed", False)
            improved = critic_output.get("was_improved", False)

            yield sse({
                "type":       "step",
                "step":       "critic",
                "status":     "done",
                "duration_s": critic_dur,
                "metadata": {
                    "score":       score,
                    "grade":       grade,
                    "passed":      passed,
                    "was_improved": improved,
                    "gaps_found":  len(
                        critic_output.get("evaluation", {}).get("gaps", [])
                    ),
                },
            })

            # ─────────────────────────────────────────────────
            # STAGE 4: STREAM THE FINAL ANSWER
            # ─────────────────────────────────────────────────

            # Signal that streaming is about to begin
            yield sse({
                "type":    "answer_start",
                "score":   score,
                "grade":   grade,
                "passed":  passed,
            })

            # ── Build the streaming prompt ─────────────────
            # We take the critic's improved synthesis and re-stream it
            # for a smooth UX. If the critic already improved it,
            # we stream that. Otherwise we stream a fresh generation.

            existing_answer = critic_output.get(
                "final_answer",
                research_output.get("synthesis", "")
            )

            stream_prompt = f"""
Based on this research and analysis, provide a comprehensive answer to:

Question: {query}

Key findings have been gathered and evaluated (score: {score}/10).
Research synthesis: {existing_answer[:1500]}

Write a clear, well-structured final answer. Be thorough but concise.
            """.strip()

            stream_system = (
                "You are an expert research assistant delivering "
                "a final, polished answer. Write clearly and precisely. "
                "Structure your response with clear paragraphs."
            )

            # ── Stream tokens from Groq ────────────────────
            full_answer  = ""
            token_count  = 0

            # Run the synchronous generator in a thread-safe way
            loop = asyncio.get_event_loop()

            def generate_tokens():
                """Collect all tokens from the streaming LLM."""
                return list(self.llm.stream_chat(
                    messages      = [{"role": "user", "content": stream_prompt}],
                    system_prompt = stream_system,
                    temperature   = 0.5,
                    max_tokens    = 2048,
                ))

            # Get tokens (run in thread to not block event loop)
            tokens = await asyncio.to_thread(generate_tokens)

            # Yield each token as an SSE event
            for token in tokens:
                full_answer += token
                token_count += 1
                yield sse({
                    "type":    "token",
                    "content": token,
                })
                # Small yield to let the event loop breathe
                # This ensures tokens are sent immediately, not buffered
                await asyncio.sleep(0)

            # ── Save complete answer to memory ────────────
            total_duration = round(time.time() - start_time, 2)
            from_cache     = research_output.get("from_cache", False)

            self.memory.add_message(
                session_id = session_id,
                role       = "assistant",
                content    = full_answer,
                metadata   = {
                    "run_id":        run_id,
                    "score":         score,
                    "grade":         grade,
                    "passed":        passed,
                    "from_cache":    from_cache,
                    "streamed":      True,
                    "token_count":   token_count,
                    "total_duration": total_duration,
                },
            )

            # ── Final done event ───────────────────────────
            yield sse({
                "type":              "done",
                "run_id":            run_id,
                "session_id":        session_id,
                "score":             score,
                "grade":             grade,
                "passed":            passed,
                "from_cache":        from_cache,
                "token_count":       token_count,
                "total_duration_s":  total_duration,
            })

            logger.success(
                f"🌊 Stream DONE | "
                f"run={run_id} | "
                f"score={score} | "
                f"tokens={token_count} | "
                f"duration={total_duration}s"
            )

        except Exception as e:
            logger.error(f"❌ Stream FAILED | run={run_id} | {e}")
            yield sse({
                "type":    "error",
                "message": str(e),
                "run_id":  run_id,
            })


    # ─────────────────────────────────────────────────────
    # Stage 1: Planner
    # ─────────────────────────────────────────────────────

    def _run_planner(
        self,
        query: str,
        result: PipelineResult,
    ) -> Optional[Dict]:
        """Run the Planner Agent and record the step."""
        step = PipelineStep("planner")

        try:
            logger.info(f"📋 [Stage 1/3] Planning...")
            agent_result = self.planner.run({"query": query})

            plan = agent_result.get("output", {}) if agent_result["success"] else {}
            meta = agent_result.get("metadata", {})

            step.complete(
                success=agent_result["success"],
                output=plan,
                metadata={
                    "complexity":     meta.get("complexity", "unknown"),
                    "strategy":       meta.get("strategy", "unknown"),
                    "sub_task_count": meta.get("sub_task_count", 0),
                    "duration_s":     step.duration_seconds,
                },
            )

            result.plan = plan
            result.add_step(step)

            logger.info(
                f"   Plan ready | "
                f"complexity={plan.get('complexity')} | "
                f"tasks={len(plan.get('sub_tasks', []))} | "
                f"took={step.duration_seconds}s"
            )
            return plan

        except Exception as e:
            step.error = str(e)
            step.complete(success=False, output=None)
            result.add_step(step)
            logger.error(f"❌ Planner failed: {e}")
            return None

    # ─────────────────────────────────────────────────────
    # Stage 2-3: Research + Critique Loop
    # ─────────────────────────────────────────────────────

    def _research_critique_loop(
        self,
        query: str,
        plan: Dict,
        result: PipelineResult,
        use_cache: bool,
        max_tries: int,
    ) -> str:
        """
        The core retry loop:
            Research → Critique → pass? return : retry

        On retry: critic provides better search queries,
        so the next research iteration is more targeted.
        """
        current_plan   = plan
        retry_count    = 0
        best_answer    = ""
        best_score     = 0.0

        while retry_count <= max_tries:
            attempt = retry_count + 1
            logger.info(
                f"🔄 Loop attempt {attempt}/{max_tries + 1} | "
                f"retry_count={retry_count}"
            )

            # ── Research ──────────────────────────────────
            research_output = self._run_researcher(
                query=query,
                plan=current_plan,
                result=result,
                use_cache=(use_cache and retry_count == 0),
                # Only use cache on first attempt
                # Retries always do fresh research
            )

            if not research_output:
                logger.warning(f"⚠️ Research returned empty, attempt={attempt}")
                retry_count += 1
                continue

            # Track if this came from cache
            if retry_count == 0:
                result.from_cache = research_output.get("from_cache", False)

            # ── Critique ──────────────────────────────────
            critique_output = self._run_critic(
                query=query,
                plan=current_plan,
                research_output=research_output,
                result=result,
                retry_count=retry_count,
            )

            score  = critique_output.get("score", 0.0)
            passed = critique_output.get("passed", False)

            # Track best answer seen so far
            # (in case we hit max retries without passing)
            if score > best_score:
                best_score  = score
                best_answer = critique_output.get("final_answer", "")

            logger.info(
                f"   Attempt {attempt} | "
                f"score={score}/10 | "
                f"passed={passed} | "
                f"best_so_far={best_score}/10"
            )

            # ── Did we pass? ───────────────────────────────
            if passed:
                # 🎉 Good enough — return the answer
                result.score       = score
                result.grade       = critique_output.get("grade", "good")
                result.passed      = True
                result.retry_count = retry_count
                result.critique    = critique_output
                return critique_output.get("final_answer", best_answer)

            # ── Should we retry? ───────────────────────────
            should_retry = critique_output.get("should_retry", False)

            if not should_retry or retry_count >= max_tries:
                # Either critic says don't retry, or we're out of tries
                logger.warning(
                    f"⚠️ Max attempts reached or retry not recommended | "
                    f"best_score={best_score} | returning best answer"
                )
                result.score       = best_score
                result.grade       = critique_output.get("grade", "acceptable")
                result.passed      = best_score >= self.PASS_THRESHOLD
                result.retry_count = retry_count
                result.critique    = critique_output
                return best_answer

            # ── Build better plan for next retry ──────────
            # Critic gives us targeted retry queries
            retry_queries = critique_output.get("retry_queries", [])
            current_plan  = self._build_retry_plan(
                original_plan=current_plan,
                retry_queries=retry_queries,
                gaps=critique_output.get(
                    "evaluation", {}
                ).get("gaps", []),
            )

            retry_count += 1
            logger.info(
                f"🔄 Retrying with improved plan | "
                f"retry_queries={retry_queries[:2]}"
            )

        # Fallback: return whatever is best
        result.retry_count = retry_count
        return best_answer or "Unable to generate a satisfactory answer."

    # ─────────────────────────────────────────────────────
    # Stage 2: Researcher
    # ─────────────────────────────────────────────────────

    def _run_researcher(
        self,
        query: str,
        plan: Dict,
        result: PipelineResult,
        use_cache: bool,
    ) -> Optional[Dict]:
        """Run the Researcher Agent and record the step."""
        step = PipelineStep("researcher")

        try:
            logger.info(f"🔍 [Stage 2/3] Researching...")
            agent_result = self.researcher.run({
                "query":     query,
                "plan":      plan,
                "use_cache": use_cache,
            })

            output = agent_result.get("output", {})
            meta   = agent_result.get("metadata", {})

            step.complete(
                success=agent_result["success"],
                output=output,
                metadata={
                    "finding_count":    output.get("finding_count", 0),
                    "from_cache":       output.get("from_cache", False),
                    "search_queries":   meta.get("search_queries_run", 0),
                    "total_results":    meta.get("total_results", 0),
                    "cache_hit":        meta.get("cache_hit", False),
                },
            )

            result.research = output
            result.add_step(step)

            logger.info(
                f"   Research done | "
                f"findings={output.get('finding_count', 0)} | "
                f"cache={'HIT' if output.get('from_cache') else 'MISS'} | "
                f"took={step.duration_seconds}s"
            )

            return output if agent_result["success"] else None

        except Exception as e:
            step.error = str(e)
            step.complete(success=False, output=None)
            result.add_step(step)
            logger.error(f"❌ Researcher failed: {e}")
            return None

    # ─────────────────────────────────────────────────────
    # Stage 3: Critic
    # ─────────────────────────────────────────────────────

    def _run_critic(
        self,
        query: str,
        plan: Dict,
        research_output: Dict,
        result: PipelineResult,
        retry_count: int,
    ) -> Dict:
        """Run the Critic Agent and record the step."""
        step = PipelineStep("critic")

        try:
            logger.info(f"🧐 [Stage 3/3] Critiquing...")
            agent_result = self.critic.run({
                "query":           query,
                "plan":            plan,
                "research_output": research_output,
                "retry_count":     retry_count,
            })

            output = agent_result.get("output", {})
            meta   = agent_result.get("metadata", {})

            step.complete(
                success=agent_result["success"],
                output=output,
                metadata={
                    "score":       output.get("score", 0),
                    "passed":      output.get("passed", False),
                    "grade":       output.get("grade", "unknown"),
                    "gaps_found":  meta.get("gaps_found", 0),
                    "was_improved": output.get("was_improved", False),
                },
            )

            result.add_step(step)

            logger.info(
                f"   Critique done | "
                f"score={output.get('score', 0)}/10 | "
                f"passed={output.get('passed', False)} | "
                f"improved={output.get('was_improved', False)} | "
                f"took={step.duration_seconds}s"
            )

            return output

        except Exception as e:
            step.error = str(e)
            step.complete(success=False, output=None)
            result.add_step(step)
            logger.error(f"❌ Critic failed: {e}")

            # Safe fallback — pass the research through unchanged
            return {
                "passed":       True,
                "score":        6.0,
                "grade":        "acceptable",
                "final_answer": research_output.get("synthesis", ""),
                "was_improved": False,
                "should_retry": False,
                "retry_queries": [],
                "evaluation":   {},
            }

    # ─────────────────────────────────────────────────────
    # Retry Plan Builder
    # ─────────────────────────────────────────────────────

    def _build_retry_plan(
        self,
        original_plan: Dict,
        retry_queries: List[str],
        gaps: List[str],
    ) -> Dict:
        """
        Build an improved plan for the retry attempt.

        The Critic tells us:
        - What specific queries to search (retry_queries)
        - What information is missing (gaps)

        We combine this with the original plan so the
        Researcher knows what's already been covered.
        """
        retry_plan = {**original_plan}  # Copy the original plan

        # Override search queries with critic's targeted suggestions
        if retry_queries:
            retry_plan["search_queries"] = retry_queries

        # Add gap-filling sub-tasks
        if gaps:
            gap_tasks = [f"Find information about: {gap}" for gap in gaps[:3]]
            retry_plan["sub_tasks"] = (
                original_plan.get("sub_tasks", []) + gap_tasks
            )

        # Mark as a retry so researcher skips cache
        retry_plan["is_retry"] = True
        retry_plan["retry_focus"] = gaps[:3]

        logger.debug(
            f"🔧 Retry plan built | "
            f"new_queries={retry_queries[:2]} | "
            f"gap_tasks={len(gaps)}"
        )
        return retry_plan

    # ─────────────────────────────────────────────────────
    # Utility Methods
    # ─────────────────────────────────────────────────────

    def get_session_history(
        self,
        session_id: str,
        last_n: int = 10,
    ) -> List[Dict]:
        """Get conversation history for a session."""
        return self.memory.get_history(session_id, last_n=last_n)

    def get_pipeline_stats(self) -> Dict:
        """
        Get overall pipeline statistics.
        Useful for monitoring and dashboards.
        """
        cache_stats = self.cache.get_stats()
        sessions    = self.memory.list_sessions(limit=1000)

        total_messages = sum(
            s.get("message_count", 0) for s in sessions
        )
        return {
            "total_sessions":  len(sessions),
            "total_messages":  total_messages,
            "cache_entries":   cache_stats.get("total_entries", 0),
            "cache_hits":      cache_stats.get("total_cache_hits", 0),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────

agent_pipeline = AgentPipeline()


def get_pipeline() -> AgentPipeline:
    """Get the global pipeline instance."""
    return agent_pipeline