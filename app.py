"""
SupportPilot Flask Application & REST API.

Uses the application factory pattern `create_app()` so automated tests can
inject isolated temporary SQLite databases, ChromaDB directories, and mocked
Gemini clients without making live API requests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from agent import SupportPilotError, ValidationError
from chatbot import SupportPilotChatbot
from config import Config
from database import DatabaseError, DatabaseManager
from rag import KnowledgeBaseError, KnowledgeBaseRAG


def create_app(
    db_path: Path | str | None = None,
    chroma_dir: Path | str | None = None,
    gemini_client: Any | None = None,
    auto_init_rag: bool = True,
) -> Flask:
    """Create and configure the SupportPilot Flask application."""
    app = Flask(
        __name__,
        template_folder=str(Config.BASE_DIR / "templates"),
        static_folder=str(Config.BASE_DIR / "static"),
    )
    app.config["SECRET_KEY"] = Config.SECRET_KEY
    app.config["JSON_SORT_KEYS"] = False

    # Initialize persistent SQLite database automatically on startup
    db = DatabaseManager(db_path=db_path or Config.DATABASE_PATH)
    db.init_db()

    # Initialize ChromaDB RAG store (gracefully tolerate missing KB files at startup)
    rag = KnowledgeBaseRAG(chroma_dir=chroma_dir or Config.CHROMA_DIR)
    rag_status = {"ready": False, "doc_count": 0, "error": ""}
    if auto_init_rag:
        try:
            count = rag.index_knowledge_base()
            rag_status = {"ready": True, "doc_count": count, "error": ""}
        except KnowledgeBaseError as exc:
            rag_status = {"ready": False, "doc_count": 0, "error": str(exc)}

    chatbot = SupportPilotChatbot(db=db, rag=rag, gemini_client=gemini_client)

    # Attach services to app extensions for easy access in tests/blueprints
    app.extensions["db"] = db
    app.extensions["rag"] = rag
    app.extensions["rag_status"] = rag_status
    app.extensions["chatbot"] = chatbot

    # ------------------------------------------------------------------
    # Page Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def index() -> str:
        """Render the main SupportPilot AI customer support dashboard."""
        return render_template(
            "index.html",
            app_name=Config.APP_NAME,
            app_subtitle=Config.APP_SUBTITLE,
            company_name=Config.COMPANY_NAME,
            model_id=Config.GEMINI_MODEL_ID,
            api_key_configured=Config.has_api_key(),
        )

    @app.route("/admin")
    def admin() -> str:
        """Render the Admin Ticket, Escalation & Orders dashboard."""
        return render_template(
            "admin.html",
            app_name=Config.APP_NAME,
            app_subtitle=Config.APP_SUBTITLE,
            company_name=Config.COMPANY_NAME,
            model_id=Config.GEMINI_MODEL_ID,
            api_key_configured=Config.has_api_key(),
        )

    # ------------------------------------------------------------------
    # Health & System Status API
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health_check():
        """Report honest backend, database, RAG, and API-key configuration status."""
        try:
            stats = db.get_stats()
            db_ok = True
            db_error = ""
        except DatabaseError as exc:
            stats = {}
            db_ok = False
            db_error = str(exc)

        kb_count = rag.count()
        key_configured = Config.has_api_key()
        overall_ok = db_ok and kb_count > 0

        return jsonify(
            {
                "status": "ok" if overall_ok else "degraded",
                "app": Config.APP_NAME,
                "version": Config.APP_VERSION,
                "company": Config.COMPANY_NAME,
                "model_id": Config.GEMINI_MODEL_ID,
                "api_key_configured": key_configured,
                # Clearly distinguish config presence from verified live connectivity
                "live_api_verified": False,
                "database": {
                    "connected": db_ok,
                    "path": str(db.db_path.name),
                    "error": db_error,
                },
                "rag": {
                    "ready": kb_count > 0,
                    "documents_indexed": kb_count,
                    "error": rag_status.get("error", ""),
                },
                "stats": stats,
            }
        ), (200 if overall_ok else 503)

    @app.route("/api/stats", methods=["GET"])
    def get_stats():
        """Return summary statistics for the admin dashboard."""
        try:
            stats = db.get_stats()
            return jsonify({"stats": stats, "model_id": Config.GEMINI_MODEL_ID})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    # ------------------------------------------------------------------
    # Conversation & Chat API
    # ------------------------------------------------------------------
    @app.route("/api/conversations", methods=["GET"])
    def list_conversations():
        """List recent conversations for the sidebar."""
        try:
            conversations = db.list_conversations(limit=30)
            return jsonify({"conversations": conversations})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/conversations/new", methods=["POST"])
    def new_conversation():
        """Create a fresh conversation session."""
        try:
            conv = db.create_conversation()
            return jsonify({"conversation": conv, "messages": []}), 201
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/conversations/<session_id>", methods=["GET"])
    def get_conversation(session_id: str):
        """Fetch conversation metadata and full message history."""
        try:
            conv = db.get_conversation(session_id)
            if not conv:
                return jsonify({"error": "Conversation not found.", "error_code": "NOT_FOUND"}), 404
            messages = db.get_messages(session_id)
            return jsonify({"conversation": conv, "messages": messages})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/conversations/<session_id>/clear", methods=["POST"])
    def clear_conversation(session_id: str):
        """Clear all messages inside an existing conversation."""
        try:
            cleared = db.clear_conversation(session_id)
            if not cleared:
                return jsonify({"error": "Conversation not found.", "error_code": "NOT_FOUND"}), 404
            return jsonify({"cleared": True, "session_id": session_id})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/conversations/<session_id>", methods=["DELETE"])
    def delete_conversation(session_id: str):
        """Delete a conversation permanently."""
        try:
            deleted = db.delete_conversation(session_id)
            if not deleted:
                return jsonify({"error": "Conversation not found.", "error_code": "NOT_FOUND"}), 404
            return jsonify({"deleted": True, "session_id": session_id})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/chat", methods=["POST"])
    def chat():
        """Handle a customer chat message through the LangGraph + Gemini agent."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(
                {
                    "error": "Request body must be valid JSON containing 'message'.",
                    "error_code": "INVALID_INPUT",
                }
            ), 400

        message = payload.get("message", "")
        if not isinstance(message, str):
            return jsonify(
                {
                    "error": "The 'message' field must be a text string.",
                    "error_code": "INVALID_INPUT",
                }
            ), 400

        session_id = str(payload.get("session_id") or "").strip()
        if not session_id:
            session_id = db.create_conversation()["session_id"]

        try:
            result = chatbot.handle_message(session_id=session_id, user_message=message)
            return jsonify(result), 200
        except ValidationError as exc:
            return jsonify({"error": exc.message, "error_code": exc.error_code}), exc.http_status
        except SupportPilotError as exc:
            return jsonify(
                {
                    "error": exc.message,
                    "error_code": exc.error_code,
                    "session_id": session_id,
                    "model_id": Config.GEMINI_MODEL_ID,
                }
            ), exc.http_status
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500
        except Exception as exc:
            return jsonify(
                {
                    "error": f"An unexpected server error occurred: {exc}",
                    "error_code": "INTERNAL_ERROR",
                }
            ), 500

    # ------------------------------------------------------------------
    # Tickets API
    # ------------------------------------------------------------------
    @app.route("/api/tickets", methods=["GET"])
    def list_tickets():
        """List support tickets with optional status and priority filters."""
        status = request.args.get("status")
        priority = request.args.get("priority")
        try:
            tickets = db.list_tickets(status=status, priority=priority)
            return jsonify({"tickets": tickets, "count": len(tickets)})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/tickets/<ticket_id>", methods=["GET"])
    def get_ticket(ticket_id: str):
        """Get full details for a single support ticket."""
        try:
            ticket = db.get_ticket(ticket_id)
            if not ticket:
                return jsonify({"error": f"Ticket '{ticket_id}' not found.", "error_code": "NOT_FOUND"}), 404
            return jsonify({"ticket": ticket})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/tickets/<ticket_id>", methods=["PATCH"])
    def update_ticket(ticket_id: str):
        """Update ticket status from the Admin Dashboard."""
        payload = request.get_json(silent=True) or {}
        new_status = str(payload.get("status", "")).strip()
        if not new_status:
            return jsonify({"error": "Status field is required.", "error_code": "INVALID_INPUT"}), 400
        try:
            updated = db.update_ticket_status(ticket_id, new_status)
            if not updated:
                return jsonify({"error": f"Ticket '{ticket_id}' not found.", "error_code": "NOT_FOUND"}), 404
            return jsonify({"ticket": updated})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "INVALID_STATUS"}), 400

    # ------------------------------------------------------------------
    # Escalations API
    # ------------------------------------------------------------------
    @app.route("/api/escalations", methods=["GET"])
    def list_escalations():
        """List human escalation records."""
        try:
            escalations = db.list_escalations()
            return jsonify({"escalations": escalations, "count": len(escalations)})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/escalations/<escalation_id>", methods=["GET"])
    def get_escalation(escalation_id: str):
        """Get full details for a single escalation."""
        try:
            escalation = db.get_escalation(escalation_id)
            if not escalation:
                return jsonify(
                    {"error": f"Escalation '{escalation_id}' not found.", "error_code": "NOT_FOUND"}
                ), 404
            return jsonify({"escalation": escalation})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    # ------------------------------------------------------------------
    # Orders API (helpful for quick lookup & admin view)
    # ------------------------------------------------------------------
    @app.route("/api/orders", methods=["GET"])
    def list_orders():
        """List sample QuickCart orders."""
        try:
            orders = db.list_orders()
            return jsonify({"orders": orders, "count": len(orders)})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    @app.route("/api/orders/<order_id>", methods=["GET"])
    def get_order(order_id: str):
        """Look up a single QuickCart order by ID."""
        try:
            order = db.get_order(order_id)
            if not order:
                return jsonify(
                    {"error": f"Order '{order_id}' not found.", "error_code": "NOT_FOUND"}
                ), 404
            return jsonify({"order": order})
        except DatabaseError as exc:
            return jsonify({"error": str(exc), "error_code": "DATABASE_ERROR"}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
