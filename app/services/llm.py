# app/services/llm.py

from groq import Groq                          # Official Groq Python SDK
from typing import Optional, List, Dict, Any
from loguru import logger
from tenacity import (                         # tenacity = retry library
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.core.config import get_settings

# Load settings once at module level
settings = get_settings()


# ─────────────────────────────────────────────────────────────────────────────
# LLM Service Class
# ─────────────────────────────────────────────────────────────────────────────

class LLMService:
    """
    A clean wrapper around the Groq API.

    WHY a class instead of plain functions?
    - Holds the client as state (one connection, reused)
    - Easy to mock in tests
    - Easy to swap to a different LLM provider later
    - Can add rate limiting, caching, etc. in one place
    """

    # Available Groq models — we define them as constants to avoid typos
    MODELS = {
        "fast":    "llama3-8b-8192",        # Fastest, lighter model (8B params)
        "smart":   "llama3-70b-8192",       # Smarter, slower (70B params)
        "default": "llama-3.1-8b-instant",  # Best balance for our agents
    }

    def __init__(self):
        """
        Initialize the Groq client.
        Called ONCE when the app starts.
        """
        # Validate the API key exists before creating the client
        if not settings.GROQ_API_KEY:
            raise ValueError(
                "❌ GROQ_API_KEY is missing! "
                "Add it to your .env file."
            )

        # Create the Groq client — this manages the HTTP connection pool
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.default_model = self.MODELS["default"]

        logger.info(f"✅ LLM Service initialized | model={self.default_model}")

    # ─────────────────────────────────────────────────────────────────────────
    # Core Method: chat()
    # ─────────────────────────────────────────────────────────────────────────

    @retry(
        # Retry up to 3 times if we hit rate limits or network errors
        stop=stop_after_attempt(3),

        # Wait 1s, then 2s, then 4s between retries (exponential backoff)
        # This is CRITICAL for production — APIs have rate limits
        wait=wait_exponential(multiplier=1, min=1, max=10),

        # Only retry on these specific exceptions (not on bad prompts etc.)
        retry=retry_if_exception_type((Exception,)),

        # Log a warning before each retry attempt
        before_sleep=lambda retry_state: logger.warning(
            f"⚠️ LLM call failed, retrying "
            f"(attempt {retry_state.attempt_number}/3)..."
        ),
    )
    def chat(
        self,
        messages: List[Dict[str, str]],   # List of {"role": "...", "content": "..."}
        model: Optional[str] = None,       # Override default model if needed
        temperature: float = 0.7,          # 0 = deterministic, 1 = creative
        max_tokens: int = 2048,            # Max length of the response
        system_prompt: Optional[str] = None,  # Optional system instructions
    ) -> str:
        """
        Send messages to Groq and get a response back.

        Args:
            messages: Conversation history in OpenAI format
            model: Which Groq model to use
            temperature: Creativity level (0.0 to 1.0)
            max_tokens: Maximum response length
            system_prompt: Instructions that shape the LLM's behavior/persona

        Returns:
            The LLM's response as a plain string

        Example:
            response = llm.chat(
                messages=[{"role": "user", "content": "What is Python?"}],
                system_prompt="You are a helpful coding tutor."
            )
        """
        # Use the default model unless caller specifies one
        selected_model = model or self.default_model

        # Build the full message list
        # System message ALWAYS goes first — it's the LLM's "instruction manual"
        full_messages = []

        if system_prompt:
            full_messages.append({
                "role": "system",
                "content": system_prompt
            })

        # Add the actual conversation messages
        full_messages.extend(messages)

        logger.debug(
            f"📤 Sending to Groq | model={selected_model} "
            f"| messages={len(full_messages)} | temp={temperature}"
        )

        # ── Make the API call ─────────────────────────────
        response = self.client.chat.completions.create(
            model=selected_model,
            messages=full_messages,         # type: ignore
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # ── Extract the text from the response ────────────
        # Groq returns a complex object; we just want the text string
        result = response.choices[0].message.content

        # Log usage stats — useful for monitoring costs
        usage = response.usage
        logger.debug(
            f"📥 Groq response received | "
            f"prompt_tokens={usage.prompt_tokens} | "
            f"completion_tokens={usage.completion_tokens} | "
            f"total_tokens={usage.total_tokens}"
        )

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Convenience Method: simple_query()
    # ─────────────────────────────────────────────────────────────────────────

    def simple_query(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> str:
        """
        Shortcut for single-turn questions (no conversation history needed).

        Instead of building the messages list yourself, just pass a string.

        Example:
            result = llm.simple_query("Summarize quantum computing in 2 sentences")
        """
        messages = [{"role": "user", "content": prompt}]
        return self.chat(
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Convenience Method: structured_query()
    # ─────────────────────────────────────────────────────────────────────────

    def structured_query(
        self,
        prompt: str,
        output_format: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Ask for a response in a specific format (JSON, bullet points, etc.)

        We'll use this heavily in agents to get predictable, parseable output.

        Example:
            result = llm.structured_query(
                prompt="List 3 key facts about Python",
                output_format='JSON array: [{"fact": "...", "detail": "..."}]'
            )
        """
        # Append format instructions to the prompt
        formatted_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT: Respond ONLY in this exact format:\n{output_format}\n"
            f"Do not add any explanation before or after."
        )

        return self.simple_query(
            prompt=formatted_prompt,
            system_prompt=system_prompt,
            temperature=0.3,  # Lower temp = more consistent/predictable output
        )


    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ):
        """
        Stream the LLM response token by token.

        Instead of waiting for the full response, this returns a
        GENERATOR that yields text chunks as they arrive from Groq.

        WHY streaming matters:
        - First token appears in ~300ms instead of 15-20 seconds
        - Users see progress immediately — feels much faster
        - Same total time, but perceived latency drops dramatically

        Usage:
            for chunk in llm.stream_chat(messages):
                print(chunk, end="", flush=True)

        Args:
            messages:      Conversation history
            system_prompt: System instructions
            temperature:   Creativity (0.0 - 1.0)
            max_tokens:    Max response length
            model:         Override default model

        Yields:
            str: Text chunks as they arrive from Groq
        """
        selected_model = model or self.default_model

        # Build message list (same as chat())
        full_messages = []
        if system_prompt:
            full_messages.append({
                "role":    "system",
                "content": system_prompt,
            })
        full_messages.extend(messages)

        logger.debug(
            f"🌊 Starting stream | "
            f"model={selected_model} | "
            f"messages={len(full_messages)}"
        )

        try:
            # ── Create streaming completion ────────────────
            # stream=True tells Groq to send tokens as they're generated
            stream = self.client.chat.completions.create(
                model       = selected_model,
                messages    = full_messages,    # type: ignore
                temperature = temperature,
                max_tokens  = max_tokens,
                stream      = True,             # ← This enables streaming!
            )

            # ── Yield each chunk as it arrives ────────────
            total_tokens = 0
            for chunk in stream:
                # Each chunk has a delta (the new text since last chunk)
                delta = chunk.choices[0].delta

                # delta.content is None for the first/last chunks
                if delta.content:
                    total_tokens += 1
                    yield delta.content   # ← Send this chunk to the caller

            logger.debug(f"🌊 Stream complete | chunks={total_tokens}")

        except Exception as e:
            logger.error(f"❌ Stream failed: {e}")
            # Yield error message so UI shows something
            yield f"\n\n[Stream error: {str(e)}]"

    def stream_simple_query(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ):
        """
        Streaming version of simple_query().
        Shortcut for single-turn streaming without building messages list.

        Usage:
            for chunk in llm.stream_simple_query("What is Python?"):
                print(chunk, end="")
        """
        messages = [{"role": "user", "content": prompt}]
        yield from self.stream_chat(
            messages      = messages,
            system_prompt = system_prompt,
            temperature   = temperature,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

# Create ONE instance of LLMService for the entire app
# All agents import THIS object — they never create their own instances
# This is the Singleton pattern — one connection pool, shared everywhere
llm_service = LLMService()