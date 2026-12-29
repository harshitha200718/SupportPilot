"""
SQLite database layer for SupportPilot.

Manages persistent storage for:
- orders (QuickCart sample & lookup records)
- conversations & messages (multi-turn conversation history)
- tickets (customer support tickets)
- escalations (human specialist escalations)

All IDs are unique and restarts never wipe existing tickets, escalations,
or conversations because order seeding uses INSERT OR IGNORE.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from config import Config


class DatabaseError(Exception):
    """Raised when a SQLite database operation fails."""


def _utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _generate_ref_id(prefix: str) -> str:
    """Generate a readable unique reference ID, e.g. TKT-20261227-A1B2C3."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    rand_part = uuid.uuid4().hex[:6].upper()
    return f"{prefix}-{date_part}-{rand_part}"


class DatabaseManager:
    """Encapsulates all SQLite connections, schema setup, and CRUD helpers."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        orders_json_path: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else Config.DATABASE_PATH
        self.orders_json_path = (
            Path(orders_json_path) if orders_json_path is not None else Config.ORDERS_JSON_PATH
        )

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a SQLite connection with row dict access and auto-commit/rollback."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def init_db(self) -> None:
        """Create required tables if missing and seed sample QuickCart orders."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    customer_email TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    category TEXT DEFAULT '',
                    quantity INTEGER NOT NULL DEFAULT 1,
                    price REAL NOT NULL DEFAULT 0.0,
                    order_date TEXT NOT NULL,
                    status TEXT NOT NULL,
                    expected_delivery TEXT,
                    delivered_date TEXT,
                    carrier TEXT DEFAULT '',
                    tracking_number TEXT DEFAULT '',
                    shipping_address TEXT DEFAULT '',
                    issue_notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New Conversation',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    intent TEXT DEFAULT '',
                    tools_used TEXT DEFAULT '[]',
                    sources TEXT DEFAULT '[]',
                    metadata TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES conversations(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                    ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    session_id TEXT DEFAULT '',
                    order_id TEXT DEFAULT '',
                    customer_name TEXT DEFAULT '',
                    customer_email TEXT DEFAULT '',
                    issue_type TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    subject TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
                CREATE INDEX IF NOT EXISTS idx_tickets_order_id ON tickets(order_id);

                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_id TEXT PRIMARY KEY,
                    session_id TEXT DEFAULT '',
                    ticket_id TEXT DEFAULT '',
                    order_id TEXT DEFAULT '',
                    customer_name TEXT DEFAULT '',
                    customer_email TEXT DEFAULT '',
                    reason TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'high',
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Pending Human Review',
                    assigned_team TEXT NOT NULL DEFAULT 'Senior Customer Specialists',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_escalations_status ON escalations(status);
                """
            )

        self.seed_orders()

    def seed_orders(self) -> int:
        """Seed sample orders from data/orders.json without overwriting existing rows."""
        if not self.orders_json_path.exists():
            return 0

        try:
            orders = json.loads(self.orders_json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatabaseError(f"Failed to read seed orders file: {exc}") from exc

        inserted = 0
        with self._connect() as conn:
            for item in orders:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO orders (
                        order_id, customer_name, customer_email, product_name,
                        category, quantity, price, order_date, status,
                        expected_delivery, delivered_date, carrier,
                        tracking_number, shipping_address, issue_notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["order_id"].strip().upper(),
                        item["customer_name"],
                        item["customer_email"],
                        item["product_name"],
                        item.get("category", ""),
                        int(item.get("quantity", 1)),
                        float(item.get("price", 0.0)),
                        item["order_date"],
                        item["status"],
                        item.get("expected_delivery"),
                        item.get("delivered_date"),
                        item.get("carrier", ""),
                        item.get("tracking_number", ""),
                        item.get("shipping_address", ""),
                        item.get("issue_notes", ""),
                    ),
                )
                if cursor.rowcount > 0:
                    inserted += 1
        return inserted

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------
    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Fetch a single order by ID (case-insensitive)."""
        normalized = order_id.strip().upper()
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE UPPER(order_id) = ?",
                (normalized,),
            ).fetchone()
        return dict(row) if row else None

    def list_orders(self) -> list[dict[str, Any]]:
        """List all orders sorted by order_id ascending."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM orders ORDER BY order_id ASC").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------
    def create_conversation(
        self,
        session_id: str | None = None,
        title: str = "New Conversation",
    ) -> dict[str, Any]:
        """Create a new conversation session record."""
        sid = session_id or f"conv-{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (sid, title, now, now),
            )
        return {
            "session_id": sid,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def ensure_conversation(self, session_id: str) -> dict[str, Any]:
        """Return an existing conversation or create it if absent."""
        existing = self.get_conversation(session_id)
        if existing:
            return existing
        return self.create_conversation(session_id=session_id)

    def get_conversation(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve conversation metadata by session ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = c.session_id) AS message_count
                FROM conversations c
                WHERE c.session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_conversations(self, limit: int = 30) -> list[dict[str, Any]]:
        """List most recently updated conversations."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = c.session_id) AS message_count
                FROM conversations c
                ORDER BY c.updated_at DESC, c.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_conversation_title(self, session_id: str, title: str) -> None:
        """Update conversation title and timestamp."""
        clean_title = (title or "New Conversation").strip()[:60]
        with self._connect() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE session_id = ?",
                (clean_title, _utc_now_iso(), session_id),
            )

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: str = "",
        tools_used: list[str] | None = None,
        sources: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a chat message and refresh the conversation timestamp."""
        self.ensure_conversation(session_id)
        now = _utc_now_iso()
        tools_json = json.dumps(tools_used or [])
        sources_json = json.dumps(sources or [])
        meta_json = json.dumps(metadata or {})

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, intent, tools_used, sources, metadata, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, intent, tools_json, sources_json, meta_json, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            msg_id = cursor.lastrowid

        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "intent": intent,
            "tools_used": tools_used or [],
            "sources": sources or [],
            "metadata": metadata or {},
            "created_at": now,
        }

    def get_messages(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Load messages for a conversation in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, intent, tools_used, sources, metadata, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["tools_used"] = self._safe_json_load(item["tools_used"], [])
            item["sources"] = self._safe_json_load(item["sources"], [])
            item["metadata"] = self._safe_json_load(item["metadata"], {})
            results.append(item)
        return results

    def clear_conversation(self, session_id: str) -> bool:
        """Delete all messages in a conversation while keeping the session record."""
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if not exists:
                return False
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE session_id = ?",
                ("New Conversation", _utc_now_iso(), session_id),
            )
        return True

    def delete_conversation(self, session_id: str) -> bool:
        """Delete a conversation and all its messages."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE session_id = ?",
                (session_id,),
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Support Tickets
    # ------------------------------------------------------------------
    def create_ticket(
        self,
        issue_type: str,
        description: str,
        order_id: str = "",
        customer_name: str = "",
        customer_email: str = "",
        priority: str = "medium",
        subject: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        """Insert a new support ticket into SQLite and return the saved record."""
        ticket_id = _generate_ref_id("TKT")
        now = _utc_now_iso()
        clean_subject = (subject or f"{issue_type.title()} Issue").strip()[:120]
        clean_order = order_id.strip().upper() if order_id else ""
        clean_priority = priority.strip().lower()
        if clean_priority not in {"low", "medium", "high", "urgent"}:
            clean_priority = "medium"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, session_id, order_id, customer_name, customer_email,
                    issue_type, priority, subject, description, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    session_id,
                    clean_order,
                    customer_name.strip(),
                    customer_email.strip(),
                    issue_type.strip(),
                    clean_priority,
                    clean_subject,
                    description.strip(),
                    "Open",
                    now,
                    now,
                ),
            )
            saved = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()

        if saved is None:
            raise DatabaseError("Ticket insertion could not be verified.")
        return dict(saved)

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        """Retrieve a single ticket by ticket_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tickets WHERE UPPER(ticket_id) = ?",
                (ticket_id.strip().upper(),),
            ).fetchone()
        return dict(row) if row else None

    def list_tickets(
        self,
        status: str | None = None,
        priority: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List support tickets with optional status/priority filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if status and status.lower() != "all":
            clauses.append("LOWER(status) = ?")
            params.append(status.strip().lower())
        if priority and priority.lower() != "all":
            clauses.append("LOWER(priority) = ?")
            params.append(priority.strip().lower())

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM tickets {where} ORDER BY created_at DESC, ticket_id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def update_ticket_status(self, ticket_id: str, new_status: str) -> dict[str, Any] | None:
        """Update the workflow status of an existing ticket."""
        allowed = {"Open", "In Progress", "Waiting on Customer", "Resolved", "Closed"}
        normalized_map = {s.lower(): s for s in allowed}
        clean = normalized_map.get(new_status.strip().lower())
        if not clean:
            raise DatabaseError(
                f"Invalid ticket status '{new_status}'. Allowed: {', '.join(sorted(allowed))}."
            )

        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE tickets SET status = ?, updated_at = ? WHERE UPPER(ticket_id) = ?",
                (clean, _utc_now_iso(), ticket_id.strip().upper()),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM tickets WHERE UPPER(ticket_id) = ?",
                (ticket_id.strip().upper(),),
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Human Escalations
    # ------------------------------------------------------------------
    def create_escalation(
        self,
        reason: str,
        summary: str,
        severity: str = "high",
        order_id: str = "",
        ticket_id: str = "",
        customer_name: str = "",
        customer_email: str = "",
        session_id: str = "",
        assigned_team: str = "",
    ) -> dict[str, Any]:
        """Insert a human escalation record into SQLite and verify insertion."""
        escalation_id = _generate_ref_id("ESC")
        now = _utc_now_iso()
        clean_severity = severity.strip().lower()
        if clean_severity not in {"medium", "high", "critical"}:
            clean_severity = "high"

        if not assigned_team:
            if clean_severity == "critical" or any(
                kw in reason.lower() for kw in ("fraud", "unauthorized", "charge", "legal", "safety")
            ):
                assigned_team = "Risk & Critical Escalations Team"
            else:
                assigned_team = "Senior Customer Specialists"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalations (
                    escalation_id, session_id, ticket_id, order_id,
                    customer_name, customer_email, reason, severity,
                    summary, status, assigned_team, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    escalation_id,
                    session_id,
                    ticket_id.strip().upper() if ticket_id else "",
                    order_id.strip().upper() if order_id else "",
                    customer_name.strip(),
                    customer_email.strip(),
                    reason.strip(),
                    clean_severity,
                    summary.strip(),
                    "Pending Human Review",
                    assigned_team,
                    now,
                ),
            )
            saved = conn.execute(
                "SELECT * FROM escalations WHERE escalation_id = ?",
                (escalation_id,),
            ).fetchone()

        if saved is None:
            raise DatabaseError("Escalation insertion could not be verified.")
        return dict(saved)

    def get_escalation(self, escalation_id: str) -> dict[str, Any] | None:
        """Retrieve a single escalation by escalation_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM escalations WHERE UPPER(escalation_id) = ?",
                (escalation_id.strip().upper(),),
            ).fetchone()
        return dict(row) if row else None

    def list_escalations(self, limit: int = 100) -> list[dict[str, Any]]:
        """List escalations sorted newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM escalations ORDER BY created_at DESC, escalation_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Dashboard stats
    # ------------------------------------------------------------------
    def get_stats(self) -> dict[str, int]:
        """Return summary counts for the Admin Dashboard and Health Check."""
        with self._connect() as conn:
            orders_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            conversations_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            total_tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            open_tickets = conn.execute(
                "SELECT COUNT(*) FROM tickets WHERE status IN ('Open', 'In Progress', 'Waiting on Customer')"
            ).fetchone()[0]
            resolved_tickets = conn.execute(
                "SELECT COUNT(*) FROM tickets WHERE status IN ('Resolved', 'Closed')"
            ).fetchone()[0]
            total_escalations = conn.execute("SELECT COUNT(*) FROM escalations").fetchone()[0]

        return {
            "total_orders": orders_count,
            "total_conversations": conversations_count,
            "total_tickets": total_tickets,
            "open_tickets": open_tickets,
            "resolved_tickets": resolved_tickets,
            "total_escalations": total_escalations,
        }

    @staticmethod
    def _safe_json_load(raw: str | None, fallback: Any) -> Any:
        if not raw:
            return fallback
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return fallback
