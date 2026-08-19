# app/api/v1/routes/agent.py

import uuid
from datetime import datetime
from loguru import logger
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.agent import (
    # Existing schemas
    AgentRequest, AgentResponse,
    LLMRequest, LLMResponse,
    ConversationRequest,
    PlannerRequest, PlannerResponse, ResearchPlan,
    ResearcherRequest, ResearcherResponse,
    ResearchFinding, ResearchSource,
    CriticRequest, CriticResponse, CriticEvaluation,
    # New pipeline schemas
    PipelineRequest, PipelineRunResponse, PipelineStepInfo,
)
from app.services.llm        import llm_service
from app.services.pipeline   import get_pipeline
from app.agents.planner      import planner_agent
from app.agents.researcher   import researcher_agent
from app.agents.critic       import critic_agent
from app.memory.conversation import conversation_memory
from app.memory.cache        import research_cache

router   = APIRouter()
pipeline = get_pipeline()


# ═════════════════════════════════════════════════════════════════════════════
# 🚀 MAIN PIPELINE ENDPOINT  (the star of the show)
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "/run",
    response_model=PipelineRunResponse,
    summary="Run Full Agent Pipeline",
    tags=["Pipeline"],
)
async def run_pipeline(request: PipelineRequest):
    """
    **The main endpoint.**

    Runs the complete multi-agent pipeline:
    1. 🗂️  Planner   — breaks query into structured plan
    2. 🔍  Researcher — gathers info using tools + cache
    3. 🧐  Critic    — scores answer, improves or retries

    Returns a rich response with the final answer, quality score,
    step-by-step audit trail, and session info for memory continuity.
    """
    logger.info(
        f"📥 Pipeline request | "
        f"query={request.query[:60]} | "
        f"session={request.session_id or 'new'}"
    )

    try:
        # One function call — pipeline handles everything
        result = pipeline.run(
            query       = request.query,
            session_id  = request.session_id,
            use_cache   = request.use_cache,
            max_retries = request.max_retries,
        )

        return PipelineRunResponse(
            run_id          = result.run_id,
            session_id      = result.session_id,
            query           = result.query,
            success         = result.success,
            final_answer    = result.final_answer,
            score           = result.score,
            grade           = result.grade,
            passed          = result.passed,
            retry_count     = result.retry_count,
            from_cache      = result.from_cache,
            total_duration_s= result.total_duration,
            steps           = [
                PipelineStepInfo(**s.to_dict())
                for s in result.steps
            ],
            error           = result.error,
        )

    except Exception as e:
        logger.error(f"❌ Pipeline endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════════════════
# 📊 PIPELINE STATS
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "/stats",
    summary="Pipeline Statistics",
    tags=["Pipeline"],
)
async def get_stats():
    """Overall stats: sessions, cache hits, total queries."""
    stats = pipeline.get_pipeline_stats()
    return {"success": True, **stats}


# ═════════════════════════════════════════════════════════════════════════════
# 🤖 INDIVIDUAL AGENT ENDPOINTS  (for testing each agent in isolation)
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "/plan",
    response_model=PlannerResponse,
    summary="Planner Agent Only",
    tags=["Agents"],
)
async def generate_plan(request: PlannerRequest):
    """Run only the Planner Agent."""
    try:
        result = planner_agent.run({"query": request.query})
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result.get("error"))
        plan = ResearchPlan(**result["output"])
        return PlannerResponse(success=True, query=request.query, plan=plan)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/research",
    response_model=ResearcherResponse,
    summary="Researcher Agent Only",
    tags=["Agents"],
)
async def run_researcher(request: ResearcherRequest):
    """Run only the Researcher Agent."""
    try:
        result = researcher_agent.run({
            "query": request.query,
            "plan":  request.plan or {},
        })
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result.get("error"))
        output = result["output"]
        return ResearcherResponse(
            success       = True,
            query         = request.query,
            synthesis     = output.get("synthesis"),
            findings      = [ResearchFinding(**f) for f in output.get("findings", [])],
            sources       = [ResearchSource(**s) for s in output.get("sources", [])],
            finding_count = output.get("finding_count", 0),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/critique",
    response_model=CriticResponse,
    summary="Critic Agent Only",
    tags=["Agents"],
)
async def critique_answer(request: CriticRequest):
    """Run only the Critic Agent."""
    try:
        result = critic_agent.run({
            "query":           request.query,
            "plan":            request.plan or {},
            "research_output": request.research_output or {
                "synthesis": request.answer,
                "findings":  [],
            },
            "retry_count": 0,
        })
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result.get("error"))
        output  = result["output"]
        ev_data = output.get("evaluation", {})
        return CriticResponse(
            success         = True,
            query           = request.query,
            passed          = output["passed"],
            score           = output["score"],
            grade           = output["grade"],
            evaluation      = CriticEvaluation(**{
                "passed":            ev_data.get("passed", output["passed"]),
                "score":             ev_data.get("score", output["score"]),
                "grade":             ev_data.get("grade", output["grade"]),
                "strengths":         ev_data.get("strengths", []),
                "gaps":              ev_data.get("gaps", []),
                "suggestions":       ev_data.get("suggestions", []),
                "should_retry":      ev_data.get("should_retry", False),
                "retry_queries":     ev_data.get("retry_queries", []),
                "verdict":           ev_data.get("verdict", ""),
                "coverage_analysis": ev_data.get("coverage_analysis", {}),
            }),
            original_answer = output["original_answer"],
            final_answer    = output["final_answer"],
            was_improved    = output["was_improved"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════════════════
# 🧠 LLM DIRECT ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "/llm/query",
    response_model=LLMResponse,
    summary="Direct LLM Query",
    tags=["LLM"],
)
async def direct_llm_query(request: LLMRequest):
    """Send a prompt directly to the LLM (no agent pipeline)."""
    try:
        response_text = llm_service.simple_query(
            prompt        = request.prompt,
            system_prompt = request.system_prompt,
            temperature   = request.temperature,
        )
        return LLMResponse(
            success    = True,
            prompt     = request.prompt,
            response   = response_text,
            model_used = llm_service.default_model,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/llm/conversation",
    summary="Multi-turn Conversation",
    tags=["LLM"],
)
async def conversation(request: ConversationRequest):
    """Stateless multi-turn conversation with the LLM."""
    try:
        messages_dict = [
            {"role": m.role, "content": m.content}
            for m in request.messages
        ]
        response_text = llm_service.chat(
            messages      = messages_dict,
            system_prompt = request.system_prompt,
            temperature   = request.temperature,
        )
        return {
            "success":       True,
            "reply":         response_text,
            "message_count": len(request.messages) + 1,
            "timestamp":     datetime.utcnow().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════════════════
# 💾 MEMORY ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "/memory/sessions",
    summary="List Sessions",
    tags=["Memory"],
)
async def list_sessions(limit: int = 20):
    sessions = conversation_memory.list_sessions(limit=limit)
    return {"success": True, "count": len(sessions), "sessions": sessions}


@router.get(
    "/memory/session/{session_id}",
    summary="Get Session History",
    tags=["Memory"],
)
async def get_session(session_id: str, last_n: int = 20):
    session = conversation_memory.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "success": True,
        "summary": conversation_memory.get_summary(session_id),
        "history": conversation_memory.get_history(session_id, last_n=last_n),
    }


@router.delete(
    "/memory/session/{session_id}",
    summary="Delete Session",
    tags=["Memory"],
)
async def delete_session(session_id: str):
    if not conversation_memory.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"success": True, "message": f"Session {session_id} deleted"}


@router.get(
    "/memory/cache/stats",
    summary="Cache Stats",
    tags=["Memory"],
)
async def get_cache_stats():
    return {"success": True, "cache": research_cache.get_stats()}


@router.delete(
    "/memory/cache/clear",
    summary="Clear Expired Cache",
    tags=["Memory"],
)
async def clear_cache():
    deleted = research_cache.clear_expired()
    return {"success": True, "deleted": deleted}


# Add to the BOTTOM of app/api/v1/routes/agent.py

from app.tools.registry import get_tool_registry as _get_registry

@router.get(
    "/tools",
    summary="List Available Tools",
    tags=["Tools"],
)
async def list_tools():
    """
    List all registered research tools and their status.
    Shows which tools are available based on API keys configured.
    """
    registry = _get_registry()
    tools    = registry.list_tools()

    return {
        "success":         True,
        "total_tools":     len(tools),
        "available_tools": [t for t in tools if t.get("available", True)],
        "tools":           tools,
        "tip": (
            "Add TAVILY_API_KEY to .env for best results. "
            "Wikipedia and ArXiv work without any API key."
        ),
    }

# Add to imports at TOP of app/api/v1/routes/agent.py
from fastapi.responses import StreamingResponse

# ─────────────────────────────────────────────────────────────────────────────
# ADD this endpoint — streaming version of /run
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/stream",
    summary="Stream Agent Pipeline",
    tags=["Pipeline"],
    response_class=StreamingResponse,
)
async def stream_pipeline(request: PipelineRequest):
    """
    **Streaming version of /run.**

    Instead of waiting for the full response, this endpoint streams:
    1. Pipeline step updates (planner → researcher → critic)
    2. The final answer token-by-token (like ChatGPT)

    Uses Server-Sent Events (SSE) format.
    Each line is: `data: {json}\\n\\n`

    Event types:
    - `pipeline_start` — Pipeline beginning
    - `step`           — Agent step update (running/done)
    - `answer_start`   — About to stream tokens
    - `token`          — One text chunk from the LLM
    - `done`           — Pipeline complete with metadata
    - `error`          — Something went wrong

    Connect from JavaScript:
```js
    const res = await fetch('/api/v1/agent/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query: 'What is RAG?'})
    });
    const reader = res.body.getReader();
    // ... read chunks
```
    """
    logger.info(
        f"🌊 Stream request | "
        f"query={request.query[:60]} | "
        f"session={request.session_id or 'new'}"
    )

    async def event_generator():
        """
        Async generator that yields SSE events.
        FastAPI's StreamingResponse consumes this.
        """
        try:
            async for event in pipeline.stream_run(
                query       = request.query,
                session_id  = request.session_id,
                use_cache   = request.use_cache,
                max_retries = request.max_retries,
            ):
                yield event
        except Exception as e:
            logger.error(f"❌ Stream generator error: {e}")
            import json as j
            yield f"data: {j.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type = "text/event-stream",   # SSE content type
        headers    = {
            # Disable buffering — critical for streaming to work!
            "Cache-Control":       "no-cache",
            "X-Accel-Buffering":   "no",     # Disable Nginx buffering
            "Connection":          "keep-alive",
            "Transfer-Encoding":   "chunked",
        },
    )