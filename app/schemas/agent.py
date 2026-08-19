# app/schemas/agent.py

from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime


# ── Existing schemas (keep these) ─────────────────────────────────────────────

class AgentRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The research question or task for the agent",
        example="What are the latest breakthroughs in quantum computing?"
    )
    session_id: Optional[str] = Field(default=None)
    max_iterations: Optional[int] = Field(default=3, ge=1, le=10)


class AgentResponse(BaseModel):
    success: bool
    query: str
    result: Optional[str] = None
    session_id: Optional[str] = None
    steps_taken: Optional[int] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    debug_mode: bool


# ── NEW: LLM-specific schemas ──────────────────────────────────────────────────

class LLMRequest(BaseModel):
    """
    For direct LLM calls (no agent pipeline).
    Useful for testing the LLM connection in isolation.
    """
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The prompt to send directly to the LLM",
        example="Explain machine learning in simple terms"
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional system instructions (persona/behavior for the LLM)",
        example="You are a concise technical writer. Use simple language."
    )
    temperature: Optional[float] = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Creativity level: 0 = focused/deterministic, 1 = creative/random"
    )
    max_tokens: Optional[int] = Field(
        default=1024,
        ge=1,
        le=8192,
        description="Maximum length of the LLM response"
    )


class LLMResponse(BaseModel):
    """
    Response from a direct LLM call.
    """
    success: bool
    prompt: str
    response: Optional[str] = None      # The LLM's answer
    model_used: str = "llama-3.1-8b-instant"
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ConversationMessage(BaseModel):
    """Represents one message in a conversation"""
    role: str = Field(..., pattern="^(user|assistant|system)$")  # Only valid roles
    content: str


class ConversationRequest(BaseModel):
    """
    Multi-turn conversation request.
    The client sends the FULL history each time.
    This is how LLMs maintain context.
    """
    messages: List[ConversationMessage] = Field(
        ...,
        min_length=1,
        description="Full conversation history"
    )
    system_prompt: Optional[str] = None
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=1.0)


# Add these NEW classes to the BOTTOM of app/schemas/agent.py
# Keep all existing classes

class ResearchPlan(BaseModel):
    """Represents a structured research plan from the Planner Agent."""
    original_query: str
    main_goal: str
    sub_tasks: List[str]
    complexity: str                    # low | medium | high
    strategy: str                      # direct_answer | research_then_synthesize | ...
    key_concepts: List[str] = []
    estimated_steps: int = 3
    requires_current_info: bool = False
    output_format: str = "structured_report"
    search_queries: List[str] = []
    fallback: bool = False


class PlannerRequest(BaseModel):
    """Request to run only the Planner Agent (for testing)."""
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        example="What are the ethical implications of AI in healthcare?"
    )


class PlannerResponse(BaseModel):
    """Response from the Planner Agent endpoint."""
    success: bool
    query: str
    plan: Optional[ResearchPlan] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# Add to the BOTTOM of app/schemas/agent.py

class ResearchFinding(BaseModel):
    """One block of research from a single tool call."""
    query: str
    tool_used: str
    result_count: int
    results: List[Dict] = []

class ResearchSource(BaseModel):
    """A source found during research."""
    title: str
    url: str
    source: str
    type: str

class ResearcherRequest(BaseModel):
    """Request to run the Researcher Agent (with or without a plan)."""
    query: str = Field(..., min_length=3, max_length=2000)
    plan: Optional[Dict] = Field(
        default=None,
        description="Optional plan from PlannerAgent. If omitted, researcher runs standalone."
    )

class ResearcherResponse(BaseModel):
    """Response from the Researcher Agent."""
    success: bool
    query: str
    synthesis: Optional[str] = None
    findings: Optional[List[ResearchFinding]] = None
    sources: Optional[List[ResearchSource]] = None
    finding_count: int = 0
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)



# Add to BOTTOM of app/schemas/agent.py

class CoverageAnalysis(BaseModel):
    """Shows whether each sub-task was covered in the answer."""
    task: str
    status: str    # "covered" | "partial" | "missing"

class CriticEvaluation(BaseModel):
    """The detailed evaluation from the Critic Agent."""
    passed: bool
    score: float                          # 0.0 to 10.0
    grade: str                            # excellent|good|acceptable|poor
    strengths: List[str] = []
    gaps: List[str] = []
    suggestions: List[str] = []
    should_retry: bool = False
    retry_queries: List[str] = []
    verdict: str = ""
    coverage_analysis: Dict = {}

class CriticRequest(BaseModel):
    """Request to run the Critic Agent."""
    query: str = Field(..., min_length=3, max_length=2000)
    answer: str = Field(
        ...,
        min_length=10,
        description="The research answer to evaluate"
    )
    plan: Optional[Dict] = Field(
        default=None,
        description="Original plan from PlannerAgent (for coverage checking)"
    )
    research_output: Optional[Dict] = Field(
        default=None,
        description="Full research output from ResearcherAgent"
    )

class CriticResponse(BaseModel):
    """Response from the Critic Agent."""
    success: bool
    query: str
    passed: bool
    score: float
    grade: str
    evaluation: Optional[CriticEvaluation] = None
    original_answer: Optional[str] = None
    final_answer: Optional[str] = None
    was_improved: bool = False
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# Add to BOTTOM of app/schemas/agent.py

class PipelineStepInfo(BaseModel):
    """Info about one step in the pipeline execution."""
    step:       str
    success:    bool
    duration_s: float
    error:      Optional[str] = None
    metadata:   Dict          = {}

class PipelineRunResponse(BaseModel):
    """
    Full response from the pipeline.
    Richer than AgentResponse — includes step-by-step audit trail.
    """
    run_id:           str
    session_id:       str
    query:            str
    success:          bool
    final_answer:     Optional[str]       = None
    score:            float               = 0.0
    grade:            str                 = "unknown"
    passed:           bool                = False
    retry_count:      int                 = 0
    from_cache:       bool                = False
    total_duration_s: float               = 0.0
    steps:            List[PipelineStepInfo] = []
    error:            Optional[str]       = None
    timestamp:        datetime            = Field(default_factory=datetime.utcnow)

class PipelineRequest(BaseModel):
    """Request to run the full agent pipeline."""
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        example="What are the latest advances in fusion energy?",
    )
    session_id:  Optional[str] = Field(
        default=None,
        description="Session ID for memory continuity",
    )
    use_cache:   bool = Field(
        default=True,
        description="Use cached research if available",
    )
    max_retries: int  = Field(
        default=2,
        ge=0,
        le=3,
        description="Max retry attempts if critic fails the answer",
    )