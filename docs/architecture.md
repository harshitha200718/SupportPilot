# SupportPilot Architecture

## High-Level Overview

SupportPilot follows a clean, layered architecture suitable for explanation in a technical evaluation or viva:

```text
Browser UI (HTML/CSS/JS)
        │  fetch() JSON API
        ▼
Flask REST Backend (app.py)
        │
        ▼
Chatbot Facade (chatbot.py)
   ├── Persists messages & titles in SQLite (database.py)
   └── Invokes LangGraph Workflow (agent.py)
             │
             ├── 1. identify_intent   (classifies intent + extracts QC-* Order IDs)
             ├── 2. retrieve_context  (queries ChromaDB RAG in rag.py)
             ├── 3. call_gemini       (google-genai SDK -> gemini-3.5-flash-lite)
             ├── 4. execute_tools     (tools.py -> lookup_order / search_policy /
             │                         create_support_ticket / escalate_to_human)
             └── 5. finalize_response (validates non-empty response + metadata)
```

---

## 1. AI Agent Workflow (LangGraph)

`agent.py` builds a compiled `StateGraph(AgentState)` with five explicit nodes:

1. **`identify_intent`**: Detects intent (`order_tracking`, `policy_faq`, `complaint`, `ticket_creation`, `escalation`, `general_support`, `out_of_scope`) and extracts QuickCart order IDs (`QC-\d+`).
2. **`retrieve_context`**: For policy, complaint, ticket, and escalation intents, queries ChromaDB and injects grounded knowledge base snippets into the user turn context. Formats conversation history into strictly alternating `user` / `model` turns ending with `user` (required by Gemini 3.5 Flash-Lite).
3. **`call_gemini`**: Invokes `gemini-3.5-flash-lite` using the official `google-genai` SDK with `types.GenerateContentConfig`:
   - Reads model ID ONLY from `config.py` (`Config.GEMINI_MODEL_ID`).
   - Does **not** pass `temperature`, `top_p`, `top_k`, `frequency_penalty`, or `presence_penalty` (unsupported/ignored on `gemini-3.5-flash-lite`).
   - Uses `ThinkingConfig(thinking_level="MINIMAL")` for low latency and cost.
   - Disables SDK automatic function calling so the LangGraph `execute_tools` node explicitly logs, validates, and returns every tool call result.
   - Retries HTTP 429 rate limits and timeouts with bounded exponential backoff (`GEMINI_MAX_RETRIES = 3`).
4. **`execute_tools`**: Executes real Python functions from `tools.py`, appends structured results to `AgentState` (`looked_up_orders`, `created_tickets`, `created_escalations`, `sources`), and sends function responses back to `call_gemini` (capped at `MAX_TOOL_ROUNDS = 4`).
5. **`finalize_response`**: Ensures a non-empty grounded reply is returned to the caller.

---

## 2. RAG Pipeline (ChromaDB)

`rag.py` implements persistent vector search over QuickCart's policies (`data/policies.txt`) and FAQs (`data/faqs.txt`):

- **Chunking**: Splits policies by `[SECTION: ...]` headers and FAQs by `Q:/A:` pairs, storing `source`, `section`, and `doc_type` metadata.
- **Embeddings**: Uses `LocalHashEmbeddingFunction`, a deterministic 384-dimensional hashed unigram/bigram embedding function with lightweight e-commerce synonym expansion (e.g., `late` → `delayed`, `broken` → `damaged`, `money` → `refund`).
  - Why? Zero external HuggingFace downloads during startup, offline testability, and reproducible cosine similarity inside ChromaDB's real persistent vector index (`storage/chroma_db/`).
- **Grounding Guardrail**: Results below `RAG_MIN_SIMILARITY` (`0.18`) are filtered out. If nothing matches, `sufficient_info` is `False` so the agent refuses to invent policies.

---

## 3. SQLite Database Schema

`database.py` automatically creates five tables on startup:

1. **`orders`**: `order_id` (PK), customer info, product, category, quantity, price, order/delivery dates, status, carrier, tracking number, address, issue notes. Seeded idempotently with `INSERT OR IGNORE` from `data/orders.json`.
2. **`conversations`**: `session_id` (PK), title, `created_at`, `updated_at`.
3. **`messages`**: `id` (PK), `session_id` (FK with `ON DELETE CASCADE`), `role`, `content`, `intent`, `tools_used` (JSON), `sources` (JSON), `metadata` (JSON), `created_at`.
4. **`tickets`**: `ticket_id` (PK, format `TKT-YYYYMMDD-XXXXXX`), `session_id`, `order_id`, customer info, `issue_type`, `priority`, `subject`, `description`, `status`, timestamps.
5. **`escalations`**: `escalation_id` (PK, format `ESC-YYYYMMDD-XXXXXX`), `session_id`, `ticket_id`, `order_id`, customer info, `reason`, `severity`, `summary`, `status`, `assigned_team`, `created_at`.

Because orders use `INSERT OR IGNORE`, restarting Flask never erases saved tickets, escalations, or conversation history.
