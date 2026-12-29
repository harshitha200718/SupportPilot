# SupportPilot — AI-Powered Customer Support Agent

**Company:** QuickCart (fictional e-commerce platform)  
**Model:** `gemini-3.5-flash-lite` (via the official `google-genai` Python SDK)  
**Stack:** Python · Flask · LangGraph · LangChain · ChromaDB · SQLite · HTML5 · CSS3 · JavaScript

SupportPilot is a full-stack, SaaS-style AI customer support agent built for college internship demonstrations, technical evaluations, and portfolio presentations. It combines real **LLM tool calling**, **Retrieval-Augmented Generation (RAG)** with ChromaDB, a **LangGraph state-machine agent workflow**, and persistent **SQLite** storage for orders, tickets, escalations, and multi-turn conversations.

---

## Features

- **Real-Time Order Tracking (`lookup_order`)**: Search QuickCart orders (`QC-1001`–`QC-1010`), display status, carrier, tracking number, expected/delivered date, and validate invalid Order IDs gracefully.
- **Policy & FAQ Assistant (`search_policy` + ChromaDB RAG)**: Grounded answers for shipping, delayed deliveries, returns, damaged products, missing items, refunds, and cancellations. Explicitly states when the knowledge base lacks sufficient information instead of inventing policies.
- **Complaint Management**: Handles delayed deliveries, damaged products, and missing/partial items with empathy, order verification, and structured next steps.
- **Persistent Support Ticket Creation (`create_support_ticket`)**: Inserts tickets directly into SQLite, generates unique `TKT-YYYYMMDD-XXXXXX` IDs, and confirms creation **only after** verified DB insertion.
- **Human Escalation (`escalate_to_human`)**: Routes urgent, complex, or sensitive complaints (double charges, fraud, safety hazards, unresolved disputes) to human specialists with unique `ESC-YYYYMMDD-XXXXXX` reference IDs.
- **Multi-Turn Conversation Management**: Saves conversation history per session in SQLite, understands follow-ups, supports switching/deleting chats, and clearing messages.
- **Modern Dark Navy & Deep Purple SaaS UI**: Responsive chat workspace, welcome screen with demo prompt cards and sample order chips, typing indicator, structured ticket/order/escalation cards, slide-over ticket drawer, and a dedicated **Admin Dashboard** (`/admin`).
- **Strict Error Handling**: Clear UI messages for missing/invalid API key, invalid model ID, HTTP 429 rate limits (bounded exponential backoff), timeouts, network errors, empty responses, invalid inputs, DB errors, and missing knowledge base files. Never silently switches models or returns fake AI responses.

---

## Project Structure

```text
SupportPilot/
├── app.py                  # Flask application factory & REST API routes
├── config.py               # Central config & single source of truth for model ID
├── agent.py                # LangGraph workflow + official google-genai SDK client
├── chatbot.py              # High-level chat orchestration & history persistence
├── database.py             # SQLite schema, auto-seeding, and CRUD manager
├── tools.py                # 4 real Python tools + Gemini schemas + LangChain wrappers
├── rag.py                  # ChromaDB vector store & local offline embedding function
├── requirements.txt        # Python dependencies
├── pytest.ini              # Pytest markers (skips live API test by default)
├── .env                    # Local secret config (ignored by Git)
├── .env.example            # Template environment file
├── .gitignore              # Keeps secrets and runtime DB out of Git
├── data/
│   ├── orders.json         # 10 sample QuickCart orders
│   ├── policies.txt        # QuickCart shipping/return/refund/escalation policies
│   └── faqs.txt            # QuickCart FAQs
├── templates/
│   ├── index.html          # Main SupportPilot chat dashboard
│   └── admin.html          # Admin ticket, escalation & orders dashboard
├── static/
│   ├── style.css           # Dark navy & deep purple SaaS stylesheet
│   └── script.js           # Fetch API client, safe markdown renderer & UI logic
├── tests/
│   ├── test_database.py    # SQLite & persistence tests
│   ├── test_rag.py         # ChromaDB RAG & missing-KB tests
│   ├── test_tools.py       # All 4 tools + validation + LangChain wrappers
│   ├── test_app.py         # Flask API route tests (mocked Gemini)
│   └── test_scenarios.py   # 12+ end-to-end scenarios + optional live API test
└── docs/
    ├── architecture.md     # Architecture, LangGraph, RAG & DB explanation
    ├── test_scenarios.md   # Test matrix & expected results
    ├── prompt_library.md   # System prompt, demo prompts & Viva Q&A
    └── limitations.md      # Honest limitations & future enhancements
```

---

## Installation & Setup

1. **Navigate to the project directory:**
   ```powershell
   cd SupportPilot
   ```

2. **(Optional but recommended) Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key in `.env`:**
   Open `SupportPilot/.env` and set your real Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL_ID=gemini-3.5-flash-lite
   GEMINI_THINKING_LEVEL=MINIMAL
   ```
   > Never commit `.env` to Git. It is already listed in `.gitignore`.

5. **Run the Flask application:**
   ```powershell
   python app.py
   ```
   On startup, SupportPilot automatically creates `storage/supportpilot.db`, seeds the 10 sample QuickCart orders (without overwriting existing tickets), and indexes `data/policies.txt` and `data/faqs.txt` into ChromaDB at `storage/chroma_db/`.

6. **Open in your browser:**
   - Main Chat Dashboard: http://127.0.0.1:5000/
   - Admin Ticket Dashboard: http://127.0.0.1:5000/admin
   - Health Check API: http://127.0.0.1:5000/api/health

---

## Running Tests

### Offline Automated Test Suite (no API key needed)
Uses mocked Gemini responses so all 12+ scenarios, DB persistence, ChromaDB RAG, tools, and Flask routes run safely with zero API cost:
```powershell
pytest -v
```

### Optional Live Gemini API Test (requires real `GEMINI_API_KEY`)
Verifies actual end-to-end connectivity and tool calling against `gemini-3.5-flash-lite`:
```powershell
pytest tests/test_scenarios.py -m live -v
```

---

## Demo Order IDs

| Order ID | Status | Scenario |
| :--- | :--- | :--- |
| `QC-1001` | Delivered | Normal order tracking / escalation demo |
| `QC-1002` | In Transit | Active courier tracking (Delhivery) |
| `QC-1003` | Delayed | Weather delay + ticket creation |
| `QC-1004` | Processing | Eligible for free cancellation |
| `QC-1005` | Delivered | Damaged item complaint demo |
| `QC-1006` | Out for Delivery | Same-day doorstep delivery |
| `QC-1007` | Cancelled | Prepaid cancellation & refund status |
| `QC-1008` | Partially Delivered | Missing/separate-parcel inquiry |
| `QC-1009` | Return Requested | Return pickup scheduled |
| `QC-1010` | Shipped | Non-cancellable dispatched order |

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Main SupportPilot chat dashboard |
| `GET` | `/admin` | Admin tickets, escalations & orders dashboard |
| `GET` | `/api/health` | DB, RAG, model ID & API-key configuration status |
| `GET` | `/api/stats` | Summary KPIs for admin dashboard |
| `GET` | `/api/conversations` | List recent conversations |
| `POST` | `/api/conversations/new` | Create a new conversation |
| `GET` | `/api/conversations/<session_id>` | Retrieve conversation history |
| `POST` | `/api/conversations/<session_id>/clear` | Clear messages in a conversation |
| `DELETE` | `/api/conversations/<session_id>` | Delete a conversation |
| `POST` | `/api/chat` | Send a message to the LangGraph + Gemini agent |
| `GET` | `/api/tickets` | List tickets (supports `?status=` and `?priority=`) |
| `GET` | `/api/tickets/<ticket_id>` | Retrieve single ticket details |
| `PATCH` | `/api/tickets/<ticket_id>` | Update ticket status |
| `GET` | `/api/escalations` | List human escalations |
| `GET` | `/api/escalations/<escalation_id>` | Retrieve single escalation details |
| `GET` | `/api/orders` | List sample QuickCart orders |
| `GET` | `/api/orders/<order_id>` | Retrieve single order details |

---

## Documentation

- [Architecture & Workflows](docs/architecture.md)
- [Test Scenarios Matrix](docs/test_scenarios.md)
- [Prompt Library & Viva Q&A](docs/prompt_library.md)
- [Limitations & Future Improvements](docs/limitations.md)
