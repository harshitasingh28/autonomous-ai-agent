# app/memory/conversation.py

import uuid
from typing import Any, Dict, List, Optional
from datetime import datetime
from loguru import logger

from app.memory.store import JSONStore


class ConversationMemory:
    """
    Manages conversation history for each user session.

    A "session" = one conversation thread (like a ChatGPT chat window).
    Each session has a unique ID and stores all messages in order.

    What gets stored per message:
    {
        "role": "user" | "assistant",
        "content": "...",
        "timestamp": "...",
        "metadata": {            ← Extra context per message
            "agent_score": 8.5,
            "tools_used": ["web_search"],
            "query_type": "research"
        }
    }

    Usage:
        memory = ConversationMemory()
        session_id = memory.create_session("quantum computing research")
        memory.add_message(session_id, "user", "What is quantum computing?")
        memory.add_message(session_id, "assistant", "Quantum computing is...")
        history = memory.get_history(session_id)
        context = memory.get_context_for_llm(session_id)  # Ready for LLM
    """

    def __init__(self):
        # All conversations stored in data/memory/conversations.json
        self.store = JSONStore("conversations")
        logger.info("✅ ConversationMemory initialized")

    # ─────────────────────────────────────────────────────
    # Session Management
    # ─────────────────────────────────────────────────────

    def create_session(
        self,
        topic: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Create a new conversation session.

        Args:
            topic: Optional description of what this session is about
            user_id: Optional user identifier

        Returns:
            session_id: Unique ID for this session (use it in all future calls)
        """
        session_id = str(uuid.uuid4())

        self.store.save(session_id, {
            "session_id": session_id,
            "topic": topic or "General conversation",
            "user_id": user_id or "anonymous",
            "messages": [],                         # Conversation history
            "message_count": 0,
            "is_active": True,
        })

        logger.info(f"🆕 New session created: {session_id[:8]}... | topic={topic}")
        return session_id

    def get_session(self, session_id: str) -> Optional[Dict]:
        """Get a session by ID. Returns None if not found."""
        return self.store.get(session_id)

    def get_or_create_session(self, session_id: Optional[str] = None) -> str:
        """
        Get existing session or create a new one.
        This is what the API uses — clients can pass a session_id
        or leave it empty to start a new conversation.
        """
        if session_id:
            session = self.get_session(session_id)
            if session:
                return session_id
            logger.warning(f"Session {session_id[:8]}... not found, creating new")

        return self.create_session()

    # ─────────────────────────────────────────────────────
    # Message Operations
    # ─────────────────────────────────────────────────────

    def add_message(
        self,
        session_id: str,
        role: str,              # "user" or "assistant"
        content: str,
        metadata: Optional[Dict] = None,
    ) -> bool:
        """
        Add a message to the conversation history.

        Args:
            session_id: Which session to add to
            role: "user" or "assistant"
            content: The message text
            metadata: Optional extra info (score, tools used, etc.)

        Returns:
            True if saved, False if session not found
        """
        session = self.store.get(session_id)
        if not session:
            logger.error(f"Session not found: {session_id}")
            return False

        # Build the message record
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            "message_index": session["message_count"],
            "metadata": metadata or {},
        }

        # Append to message list
        session["messages"].append(message)
        session["message_count"] += 1
        session["last_activity"] = datetime.utcnow().isoformat()

        # Update topic from first user message if not set
        if role == "user" and session["message_count"] == 1:
            session["topic"] = content[:100]  # First message as topic

        self.store.save(session_id, session)
        logger.debug(
            f"💬 Message added | session={session_id[:8]}... | "
            f"role={role} | len={len(content)}"
        )
        return True

    def get_history(
        self,
        session_id: str,
        last_n: Optional[int] = None,
    ) -> List[Dict]:
        """
        Get conversation history for a session.

        Args:
            session_id: The session to retrieve
            last_n: If set, only return the last N messages
                    (prevents context window overflow)

        Returns:
            List of message dicts in chronological order
        """
        session = self.store.get(session_id)
        if not session:
            return []

        messages = session.get("messages", [])

        # Return last N messages if requested
        if last_n and len(messages) > last_n:
            messages = messages[-last_n:]

        return messages

    def get_context_for_llm(
        self,
        session_id: str,
        last_n: int = 10,       # Last 10 messages = good balance
    ) -> List[Dict[str, str]]:
        """
        Get conversation history formatted for the LLM.

        The LLM expects: [{"role": "user"|"assistant", "content": "..."}]
        This method strips our metadata and returns clean LLM-ready format.

        Args:
            session_id: The session
            last_n: How many past messages to include
                    (too many = expensive/slow, too few = loses context)

        Returns:
            List of {"role": ..., "content": ...} dicts for the LLM
        """
        history = self.get_history(session_id, last_n=last_n)

        # Strip everything except role and content
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in history
        ]

    def get_summary(self, session_id: str) -> Dict[str, Any]:
        """
        Get a summary of a session (for display/debugging).
        """
        session = self.store.get(session_id)
        if not session:
            return {}

        messages = session.get("messages", [])
        user_messages = [m for m in messages if m["role"] == "user"]
        assistant_messages = [m for m in messages if m["role"] == "assistant"]

        return {
            "session_id": session_id,
            "topic": session.get("topic"),
            "message_count": session.get("message_count", 0),
            "user_messages": len(user_messages),
            "assistant_messages": len(assistant_messages),
            "created_at": session.get("_created_at"),
            "last_activity": session.get("last_activity"),
            "is_active": session.get("is_active", True),
            "first_query": user_messages[0]["content"][:100] if user_messages else None,
        }

    def list_sessions(self, limit: int = 20) -> List[Dict]:
        """List recent sessions (newest first)."""
        records = self.store.find(limit=limit, sort_by="_updated_at")
        return [self.get_summary(r["session_id"]) for r in records]

    def delete_session(self, session_id: str) -> bool:
        """Permanently delete a session and all its messages."""
        return self.store.delete(session_id)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────
conversation_memory = ConversationMemory()