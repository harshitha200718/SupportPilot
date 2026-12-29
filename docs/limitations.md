# Limitations & Future Improvements

## Current Limitations

1. **Local Hash Embeddings vs. Neural Embeddings**:  
   SupportPilot currently uses `LocalHashEmbeddingFunction` (deterministic 384-dim hashed unigrams/bigrams + synonyms) inside ChromaDB so the app starts instantaneously and works 100% offline. While effective for the QuickCart knowledge base, deep paraphrasing or multilingual queries will be less accurate than neural embeddings such as Gemini Embeddings.
2. **Sample/Simulated Orders**:  
   Orders in `data/orders.json` are fictional seed records stored in SQLite; there is no live e-commerce checkout or courier webhook integration.
3. **No User Authentication / Role-Based Access**:  
   The `/admin` dashboard and ticket endpoints are open locally for easy college demonstration and do not yet enforce login/RBAC.
4. **Rule-Based Pre-Routing**:  
   Intent classification (`identify_intent`) uses transparent keyword heuristics to save extra LLM calls per turn. Subtle phrasing can fall back to `general_support`, where Gemini still handles tool calling correctly.
5. **No File/Image Upload for Damaged Items**:  
   Customers are advised to keep photos of damaged products, but uploading images directly in chat is not yet implemented.
6. **Live Gemini API Verification Depends on User Key**:  
   The repository ships with a blank `GEMINI_API_KEY=` in `.env`, so live connectivity against `gemini-3.5-flash-lite` must be verified after the user supplies their own key (`pytest tests/test_scenarios.py -m live`).

## Future Improvements

- Add Gemini multimodal image upload for damaged-product claim verification.
- Add optional Gemini Embedding model toggle alongside the offline ChromaDB embedder.
- Add JWT/session authentication for customer accounts and admin operators.
- Add email/WhatsApp webhook notifications when tickets (`TKT-...`) or escalations (`ESC-...`) change status.
- Add streaming token responses via Server-Sent Events (SSE) in Flask for even snappier chat UX.
- Add analytics charts (intent distribution, resolution time, escalation rate) in the Admin Dashboard.
