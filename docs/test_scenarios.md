# SupportPilot Test Scenarios

## Automated Offline Scenarios (`tests/test_scenarios.py`)

All 12 core scenarios (plus 4 error-handling tests) run offline using mocked Gemini responses (`ScriptedGeminiClient`) so they never consume live API quota.

| # | Test Scenario | Mocked / Tool Flow | Expected Outcome | Live Key Required? |
| :- | :--- | :--- | :--- | :- |
| 1 | Valid order lookup (`QC-1002`) | `lookup_order("QC-1002")` | Intent `order_tracking`, order card populated, status `In Transit` | No (mocked LLM) |
| 2 | Invalid order lookup (`QC-9999`) | `lookup_order("QC-9999")` | `found: False` passed to model, polite not-found reply | No (mocked LLM) |
| 3 | Delivery delay question (`QC-1003`) | RAG + `lookup_order("QC-1003")` | Intent `complaint`, policy sources attached, status `Delayed` | No (mocked LLM) |
| 4 | Return policy question | ChromaDB RAG injection | Intent `policy_faq`, `15-day` policy snippet injected & cited | No (mocked LLM) |
| 5 | Refund policy question | ChromaDB RAG injection | Intent `policy_faq`, UPI/card timelines grounded in KB | No (mocked LLM) |
| 6 | Damaged product complaint (`QC-1005`) | `create_support_ticket` | Ticket inserted in SQLite, `TKT-...` confirmed in reply | No (mocked LLM) |
| 7 | Missing product complaint (`QC-1008`) | `lookup_order` + `create_support_ticket` | Detects `Partially Delivered`, creates ticket | No (mocked LLM) |
| 8 | Explicit ticket creation (`QC-1003`) | `create_support_ticket` | Intent `ticket_creation`, ticket persisted in SQLite | No (mocked LLM) |
| 9 | Human escalation (double charge) | `escalate_to_human` | Intent `escalation`, `ESC-...` saved & returned | No (mocked LLM) |
| 10 | Follow-up conversation | 2-turn Flask `/api/chat` | History persisted in SQLite and passed into turn 2 | No (mocked LLM) |
| 11 | Empty input | Direct validation | Raises `ValidationError` / HTTP 400 `INVALID_INPUT` | No |
| 12 | Unrelated question | Out-of-scope routing | Intent `out_of_scope`, politely scopes back to QuickCart | No (mocked LLM) |
| 13 | Missing API key | Real client path with empty key | Raises `MissingAPIKeyError` (no fake response) | No |
| 14 | Rate limit (HTTP 429) | Bounded retry test | Retries up to `GEMINI_MAX_RETRIES`, then raises `RateLimitError` | No |
| 15 | Invalid API key (401) | Non-retryable auth failure | Fails immediately (1 call), raises `InvalidAPIKeyError` | No |
| 16 | Empty AI response | Blank text response | Raises `EmptyResponseError` | No |

## Live API Test (Separate Marker)

| Test | Command | Requirement |
| :--- | :--- | :--- |
| `test_live_gemini_api_integration` | `pytest tests/test_scenarios.py -m live -v` | Valid `GEMINI_API_KEY` in `.env` with access to `gemini-3.5-flash-lite` |
