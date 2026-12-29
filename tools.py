"""
Executable AI tools for SupportPilot.

Implements the four core Python functions connected to the LangGraph agent and
Google Gemini tool calling:
1. lookup_order()
2. search_policy()
3. create_support_ticket()
4. escalate_to_human()

Also exposes:
- Google Gen AI FunctionDeclaration schemas for Gemini tool calling
- LangChain StructuredTool wrappers for framework compatibility
- Safe tool dispatch helper with argument validation
"""

from __future__ import annotations

import re
from typing import Any

from google.genai import types
from langchain_core.tools import StructuredTool

from database import DatabaseError, DatabaseManager
from rag import KnowledgeBaseRAG

# Regex matching QuickCart order IDs such as QC-1001
ORDER_ID_PATTERN = re.compile(r"^QC-\d{3,10}$", re.IGNORECASE)


def lookup_order(order_id: str, db: DatabaseManager | None = None) -> dict[str, Any]:
    """
    Look up a QuickCart order in SQLite by Order ID.

    Returns order status, product details, carrier, tracking number, and dates,
    or a clear error dictionary if the ID is invalid or not found.
    """
    clean_id = (order_id or "").strip().upper()
    if not clean_id:
        return {
            "found": False,
            "error": "Order ID is required (for example, QC-1001).",
        }

    # Check obvious malformed IDs early while still being friendly
    if not ORDER_ID_PATTERN.match(clean_id):
        return {
            "found": False,
            "order_id": clean_id,
            "error": (
                f"'{clean_id}' is not a valid QuickCart Order ID format. "
                "QuickCart order IDs start with 'QC-' followed by digits (e.g., QC-1001)."
            ),
        }

    manager = db or DatabaseManager()
    try:
        order = manager.get_order(clean_id)
    except DatabaseError as exc:
        return {
            "found": False,
            "order_id": clean_id,
            "error": f"Unable to look up order due to a database error: {exc}",
        }

    if not order:
        return {
            "found": False,
            "order_id": clean_id,
            "error": f"No QuickCart order was found with ID '{clean_id}'. Please double-check the Order ID.",
        }

    return {
        "found": True,
        "order": order,
        "message": f"Order {order['order_id']} found with status '{order['status']}'.",
    }


def search_policy(query: str, rag: KnowledgeBaseRAG | None = None) -> dict[str, Any]:
    """
    Search the QuickCart ChromaDB knowledge base for shipping, return, refund,
    cancellation, complaint, and FAQ policies.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {
            "found": False,
            "sufficient_info": False,
            "results": [],
            "message": "A search query is required to look up company policies.",
        }

    store = rag or KnowledgeBaseRAG()
    return store.search(clean_query)


def create_support_ticket(
    issue_type: str,
    description: str,
    order_id: str = "",
    customer_name: str = "",
    customer_email: str = "",
    priority: str = "medium",
    subject: str = "",
    session_id: str = "",
    db: DatabaseManager | None = None,
) -> dict[str, Any]:
    """
    Create a persistent support ticket in SQLite.

    Returns confirmation and the generated ticket_id ONLY after the row is
    successfully inserted and verified in SQLite.
    """
    clean_issue_type = (issue_type or "").strip()
    clean_description = (description or "").strip()

    if not clean_issue_type:
        return {
            "created": False,
            "error": "Issue type is required (e.g., Delayed Delivery, Damaged Product, Missing Item).",
        }
    if len(clean_description) < 8:
        return {
            "created": False,
            "error": "Please provide a brief description of the issue (at least 8 characters).",
        }

    clean_order_id = (order_id or "").strip().upper()
    manager = db or DatabaseManager()

    order_verified = False
    order_warning = ""
    if clean_order_id:
        try:
            existing_order = manager.get_order(clean_order_id)
            if existing_order:
                order_verified = True
                if not customer_name:
                    customer_name = existing_order.get("customer_name", "")
                if not customer_email:
                    customer_email = existing_order.get("customer_email", "")
            else:
                order_warning = f"Note: Order ID '{clean_order_id}' was not found in the orders database."
        except DatabaseError:
            order_warning = "Note: Could not verify order ID against database."

    try:
        ticket = manager.create_ticket(
            issue_type=clean_issue_type,
            description=clean_description,
            order_id=clean_order_id,
            customer_name=customer_name,
            customer_email=customer_email,
            priority=priority or "medium",
            subject=subject or f"{clean_issue_type.title()} - {clean_order_id or 'General'}",
            session_id=session_id,
        )
    except DatabaseError as exc:
        return {
            "created": False,
            "error": f"Failed to save support ticket to the database: {exc}",
        }

    result: dict[str, Any] = {
        "created": True,
        "ticket_id": ticket["ticket_id"],
        "ticket": ticket,
        "order_verified": order_verified,
        "message": (
            f"Support ticket {ticket['ticket_id']} has been successfully created "
            f"and saved to QuickCart's database with priority '{ticket['priority']}'."
        ),
    }
    if order_warning:
        result["warning"] = order_warning
    return result


def escalate_to_human(
    reason: str,
    summary: str,
    severity: str = "high",
    order_id: str = "",
    ticket_id: str = "",
    customer_name: str = "",
    customer_email: str = "",
    session_id: str = "",
    db: DatabaseManager | None = None,
) -> dict[str, Any]:
    """
    Escalate a complex, unresolved, or sensitive complaint to human support.

    Saves the escalation record in SQLite and returns the unique Escalation
    Reference ID (ESC-...) only after confirmed database insertion.
    """
    clean_reason = (reason or "").strip()
    clean_summary = (summary or "").strip()

    if not clean_reason:
        return {
            "escalated": False,
            "error": "An escalation reason is required.",
        }
    if len(clean_summary) < 8:
        return {
            "escalated": False,
            "error": "A clear summary of the customer's complaint is required for escalation.",
        }

    clean_order_id = (order_id or "").strip().upper()
    manager = db or DatabaseManager()

    if clean_order_id and (not customer_name or not customer_email):
        try:
            existing_order = manager.get_order(clean_order_id)
            if existing_order:
                customer_name = customer_name or existing_order.get("customer_name", "")
                customer_email = customer_email or existing_order.get("customer_email", "")
        except DatabaseError:
            pass

    try:
        escalation = manager.create_escalation(
            reason=clean_reason,
            summary=clean_summary,
            severity=severity or "high",
            order_id=clean_order_id,
            ticket_id=ticket_id,
            customer_name=customer_name,
            customer_email=customer_email,
            session_id=session_id,
        )
    except DatabaseError as exc:
        return {
            "escalated": False,
            "error": f"Failed to save escalation to the database: {exc}",
        }

    return {
        "escalated": True,
        "escalation_id": escalation["escalation_id"],
        "escalation": escalation,
        "message": (
            f"Escalation {escalation['escalation_id']} has been saved and assigned to "
            f"'{escalation['assigned_team']}' with severity '{escalation['severity']}'."
        ),
    }


def get_gemini_tool_declarations() -> types.Tool:
    """Return Google Gen AI SDK FunctionDeclarations for the four core tools."""
    declarations = [
        types.FunctionDeclaration(
            name="lookup_order",
            description=(
                "Retrieve real QuickCart order details (status, product, price, carrier, "
                "tracking number, expected/delivered date, and courier notes) from SQLite."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The QuickCart Order ID, e.g. QC-1001 or QC-1003.",
                    }
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="search_policy",
            description=(
                "Search QuickCart's official policies and FAQs in ChromaDB for shipping, "
                "delayed delivery, returns, damaged products, missing items, refunds, "
                "cancellations, and escalation rules."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language policy or FAQ query to search for.",
                    }
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="create_support_ticket",
            description=(
                "Create a real QuickCart support ticket stored in SQLite for issues such as "
                "delayed delivery, damaged product, missing items, wrong item, or billing issues. "
                "Only tell the customer a ticket is created after this tool returns created=true."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "issue_type": {
                        "type": "string",
                        "description": "Category such as 'Delayed Delivery', 'Damaged Product', 'Missing Item', 'Refund Request', or 'General Complaint'.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed description of the customer's issue.",
                    },
                    "order_id": {
                        "type": "string",
                        "description": "QuickCart Order ID if provided (e.g., QC-1003).",
                    },
                    "customer_name": {
                        "type": "string",
                        "description": "Customer's full name if known.",
                    },
                    "customer_email": {
                        "type": "string",
                        "description": "Customer's email address if known.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Ticket priority level.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Short ticket subject line.",
                    },
                },
                "required": ["issue_type", "description"],
            },
        ),
        types.FunctionDeclaration(
            name="escalate_to_human",
            description=(
                "Escalate complex, unresolved, urgent, or sensitive complaints (such as suspected "
                "fraud, unauthorized charges, double billing, safety hazards, legal threats, or "
                "explicit requests for a human agent/manager) to QuickCart's human specialist team "
                "and generate an Escalation Reference ID (ESC-...)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short reason for human escalation.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Complete context summary for the human specialist.",
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["medium", "high", "critical"],
                        "description": "Severity of the escalation.",
                    },
                    "order_id": {
                        "type": "string",
                        "description": "Related QuickCart Order ID if known.",
                    },
                    "ticket_id": {
                        "type": "string",
                        "description": "Related support ticket ID (TKT-...) if already created.",
                    },
                    "customer_name": {
                        "type": "string",
                        "description": "Customer's name if known.",
                    },
                    "customer_email": {
                        "type": "string",
                        "description": "Customer's email if known.",
                    },
                },
                "required": ["reason", "summary"],
            },
        ),
    ]
    return types.Tool(function_declarations=declarations)


def build_langchain_tools(
    db: DatabaseManager,
    rag: KnowledgeBaseRAG,
    session_id: str = "",
) -> list[StructuredTool]:
    """Wrap the four real Python tools as LangChain StructuredTool objects."""
    return [
        StructuredTool.from_function(
            func=lambda order_id: lookup_order(order_id=order_id, db=db),
            name="lookup_order",
            description="Look up a QuickCart order by Order ID in SQLite.",
        ),
        StructuredTool.from_function(
            func=lambda query: search_policy(query=query, rag=rag),
            name="search_policy",
            description="Search QuickCart policies and FAQs in ChromaDB.",
        ),
        StructuredTool.from_function(
            func=lambda issue_type, description, order_id="", customer_name="", customer_email="", priority="medium", subject="": create_support_ticket(
                issue_type=issue_type,
                description=description,
                order_id=order_id,
                customer_name=customer_name,
                customer_email=customer_email,
                priority=priority,
                subject=subject,
                session_id=session_id,
                db=db,
            ),
            name="create_support_ticket",
            description="Create a persistent QuickCart support ticket in SQLite.",
        ),
        StructuredTool.from_function(
            func=lambda reason, summary, severity="high", order_id="", ticket_id="", customer_name="", customer_email="": escalate_to_human(
                reason=reason,
                summary=summary,
                severity=severity,
                order_id=order_id,
                ticket_id=ticket_id,
                customer_name=customer_name,
                customer_email=customer_email,
                session_id=session_id,
                db=db,
            ),
            name="escalate_to_human",
            description="Escalate a complaint to a human specialist and save to SQLite.",
        ),
    ]


def execute_tool_call(
    tool_name: str,
    args: dict[str, Any] | None,
    db: DatabaseManager,
    rag: KnowledgeBaseRAG,
    session_id: str = "",
) -> dict[str, Any]:
    """Safely dispatch a tool call requested by Gemini to the real Python function."""
    safe_args = dict(args or {})

    if tool_name == "lookup_order":
        return lookup_order(order_id=str(safe_args.get("order_id", "")), db=db)

    if tool_name == "search_policy":
        return search_policy(query=str(safe_args.get("query", "")), rag=rag)

    if tool_name == "create_support_ticket":
        return create_support_ticket(
            issue_type=str(safe_args.get("issue_type", "")),
            description=str(safe_args.get("description", "")),
            order_id=str(safe_args.get("order_id", "")),
            customer_name=str(safe_args.get("customer_name", "")),
            customer_email=str(safe_args.get("customer_email", "")),
            priority=str(safe_args.get("priority", "medium")),
            subject=str(safe_args.get("subject", "")),
            session_id=session_id,
            db=db,
        )

    if tool_name == "escalate_to_human":
        return escalate_to_human(
            reason=str(safe_args.get("reason", "")),
            summary=str(safe_args.get("summary", "")),
            severity=str(safe_args.get("severity", "high")),
            order_id=str(safe_args.get("order_id", "")),
            ticket_id=str(safe_args.get("ticket_id", "")),
            customer_name=str(safe_args.get("customer_name", "")),
            customer_email=str(safe_args.get("customer_email", "")),
            session_id=session_id,
            db=db,
        )

    return {
        "error": f"Unknown tool '{tool_name}'. Available tools: lookup_order, search_policy, create_support_ticket, escalate_to_human."
    }
