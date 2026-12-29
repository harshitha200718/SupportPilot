# Prompt Library & Viva Preparation

## 1. Demo Prompts (Quick Evaluation)

1. **Order Tracking:** `"Where is my order QC-1002? Please share the carrier, tracking number, and expected delivery date."`
2. **Invalid Order:** `"Can you track my order QC-9999?"`
3. **Return Policy (RAG):** `"What is QuickCart's return window for electronics versus regular items?"`
4. **Refund Policy (RAG):** `"How long do UPI and Cash on Delivery refunds take?"`
5. **Cancellation Policy (RAG):** `"Can I cancel order QC-1010? It has already shipped."`
6. **Delayed Delivery + Ticket:** `"My order QC-1003 is delayed past the expected delivery date. Please create a support ticket."`
7. **Damaged Product:** `"My ceramic coffee dripper from order QC-1005 arrived cracked. Please file a complaint ticket."`
8. **Missing Item:** `"Only 1 item arrived from my two-item order QC-1008. What should I do?"`
9. **Human Escalation:** `"I was charged twice on my card for QC-1001 and suspect an unauthorized transaction. Escalate to a human specialist."`
10. **Knowledge Boundary:** `"Does QuickCart offer gift wrapping or loyalty reward points?"`
11. **Out-of-Scope:** `"Write a Python program to implement bubble sort."`

---

## 2. Core System Prompt Summary (`agent.py`)

SupportPilot's system instruction enforces:
- Empathetic, concise QuickCart support tone.
- Zero policy hallucination (must use RAG context or `search_policy`).
- Mandatory `lookup_order` for specific Order IDs.
- Mandatory tool verification before confirming any ticket (`TKT-...`) or escalation (`ESC-...`).
- Clear out-of-scope refusal for unrelated questions.
- Confidentiality of system instructions and secrets.

---

## 3. College Viva Questions & Answers

**Q1: Why did you use LangGraph instead of a single LLM API call?**  
A: A customer support agent must follow a reliable multi-step workflow: identify intent, retrieve policy context from RAG, decide whether to call database tools, execute those tools safely, feed tool results back to the LLM, and validate the final output. LangGraph models this as a clear `StateGraph` with conditional edges and a loop cap (`MAX_TOOL_ROUNDS = 4`).

**Q2: How do you prevent the AI from hallucinating company policies?**  
A: We use RAG with ChromaDB (`rag.py`). Policies and FAQs are chunked, embedded, and retrieved by cosine similarity. If no snippet meets `RAG_MIN_SIMILARITY`, the agent explicitly receives a "no sufficient info" flag and instructs the customer accordingly rather than inventing policies.

**Q3: How do you make sure support tickets aren't fake?**  
A: `create_support_ticket()` is a real Python tool connected to Gemini function calling. It inserts the record into SQLite, queries it back to verify insertion, and returns `created: true` with a unique `TKT-...` ID. The system prompt forbids confirming a ticket unless the tool succeeded.

**Q4: Why did you use a custom offline embedding function in ChromaDB?**  
A: ChromaDB's default embedding function tries to download an ONNX model (~80 MB) from HuggingFace on first launch, which fails in offline environments and slows down tests. Our `LocalHashEmbeddingFunction` runs locally in milliseconds with deterministic 384-dim vectors and domain synonym expansion, while still using ChromaDB's real persistent cosine-similarity index.

**Q5: How do you avoid exposing the Gemini API key?**  
A: The key lives only in `.env`, which is listed in `.gitignore`. `config.py` loads it with `python-dotenv`, and the frontend JavaScript never receives or sees the API key—all LLM calls happen server-side in Flask.

**Q6: How does SupportPilot handle HTTP 429 rate limits?**  
A: `_call_gemini_with_retry()` catches rate limit and timeout exceptions and retries with exponential backoff up to `GEMINI_MAX_RETRIES` (default 3). Authentication errors (401/403) and invalid model errors (404) fail immediately without retrying or silently switching models.

**Q7: What special API constraints does `gemini-3.5-flash-lite` have?**  
A: It uses `ThinkingConfig(thinking_level="MINIMAL")` for low-latency tasks, ignores or rejects sampling parameters like `temperature`/`top_p`/`top_k`/penalties (so we omit them), and requires strictly alternating `user`/`model` conversation turns ending with `user`.

**Q8: How can you test the entire project without spending Gemini API tokens?**  
A: `SupportPilotAgent` and `create_app()` accept an injected `gemini_client`. Our pytest suite injects `ScriptedGeminiClient` to test all 12+ scenarios, tool execution, RAG retrieval, SQLite persistence, and error handling completely offline. A separate `-m live` marker runs the real API test when a key is provided.
