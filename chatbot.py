"""
High-level SupportPilot chatbot service.

Bridges Flask routes with SQLite conversation persistence and the LangGraph AI
agent. Saves user messages before invoking the agent and persists assistant
responses (with intent, tools used, RAG sources, and ticket/escalation metadata).
"""

from __future__ import annotations

from typing import Any

from agent import SupportPilotAgent, ValidationError
from config import Config
from database import DatabaseManager
from rag import KnowledgeBaseRAG


def _build_session_title(message: str) -> str:
    """Create a clean, concise sidebar title from the first customer message."""
    clean = " ".join((message or "").strip().split())
    if len(clean) <= 42:
        return clean or "New Conversation"
    return clean[:39].rstrip() + "..."


class SupportPilotChatbot:
    """Coordinates conversation history, validation, and AI agent execution."""

    def __init__(
        self,
        db: DatabaseManager,
        rag: KnowledgeBaseRAG,
        gemini_client: Any | None = None,
    ) -> None:
        self.db = db
        self.rag = rag
        self.agent = SupportPilotAgent(db=db, rag=rag, gemini_client=gemini_client)

    def handle_message(self, session_id: str, user_message: str) -> dict[str, Any]:
        """
        Process one customer chat turn end-to-end.

        Raises SupportPilotError subclasses on invalid input or API failures
        without returning fake AI responses.
        """
        clean_msg = (user_message or "").strip()
        if not clean_msg:
            raise ValidationError("Please enter a message before sending.")
        if len(clean_msg) > Config.MAX_USER_MESSAGE_LENGTH:
            raise ValidationError(
                f"Message is too long ({len(clean_msg)} chars). "
                f"Maximum allowed is {Config.MAX_USER_MESSAGE_LENGTH} characters."
            )

        conv = self.db.ensure_conversation(session_id)
        prior_messages = self.db.get_messages(session_id, limit=Config.MAX_HISTORY_MESSAGES)

        # Invoke LangGraph agent BEFORE storing the turn? No: validate API/run agent,
        # save user message so users retain what they typed, and only save assistant
        # message when a real response is produced.
        user_record = self.db.add_message(
            session_id=session_id,
            role="user",
            content=clean_msg,
        )

        # Update sidebar title on the first message of the conversation
        if conv.get("title") == "New Conversation" or not prior_messages:
            self.db.update_conversation_title(session_id, _build_session_title(clean_msg))

        result = self.agent.run(
            user_message=clean_msg,
            session_id=session_id,
            history=prior_messages,
        )

        metadata = {
            "orders": result["orders"],
            "tickets": result["tickets"],
            "escalations": result["escalations"],
            "model_id": result["model_id"],
        }

        assistant_record = self.db.add_message(
            session_id=session_id,
            role="assistant",
            content=result["reply"],
            intent=result["intent"],
            tools_used=result["tools_used"],
            sources=result["sources"],
            metadata=metadata,
        )

        updated_conv = self.db.get_conversation(session_id)

        return {
            "session_id": session_id,
            "conversation": updated_conv,
            "user_message": user_record,
            "assistant_message": assistant_record,
            "reply": result["reply"],
            "intent": result["intent"],
            "tools_used": result["tools_used"],
            "sources": result["sources"],
            "orders": result["orders"],
            "tickets": result["tickets"],
            "escalations": result["escalations"],
            "model_id": result["model_id"],
        }
