# AGENTS.md: Developer & AI Coding Agent Guidelines

## 1. Project Overview
FreightIQ is a freight carrier query routing and retrieval system. It utilizes LangGraph for stateful workflow orchestration, Groq for fast LLM inference (`qwen/qwen3.8-27b`), ChromaDB for dense vector retrieval (`all-MiniLM-L6-v2`), ONNX Runtime (`fastembed`) CrossEncoder (`Xenova/ms-marco-MiniLM-L-6-v2`) for re-ranking, and SQLite (WAL mode) for structured querying.

## 2. Core Operational Directives
When inspecting, refactoring, or extending FreightIQ:
1. **Never Break Read-Only SQL Safety**: The SQL tool must always enforce `SELECT`/`WITH`-only statements, wrap user queries in a bounded subquery `LIMIT 25` (with `fetchmany()`), open SQLite via percent-encoded `file:DB?mode=ro` (`_ro_sqlite_uri`), and keep the read-only `set_authorizer` and `set_progress_handler` deadline active.
2. **Preserve Fallbacks**:
   - `rag/reranker.py` must maintain the dense embedding cosine fallback if the CrossEncoder fails to load.
   - `agent/tools.py::web_search` must maintain the DuckDuckGo (`ddgs`) fallback if `TAVILY_API_KEY` is not provided.
   - `agent/nodes.py` must maintain the sibling model fallback if Groq encounters rate limits or errors with `qwen/qwen3.8-27b` (failover target: `openai/gpt-oss-120b` — `qwen/qwen3.6-27b` does not exist on Groq).
3. **Guardrails**:
   - Do not remove turn-scoped loop detection in `agent/nodes.py`.
   - Keep context truncation to the last 8 messages (aligned to `HumanMessage`) to stay within LLM token quotas.
4. **Idempotency**: All database population must go through `scripts/seed_db.py`. Do not create non-standard sqlite initialization routines.

## 3. Standard Verification Commands
Always run these commands before committing changes:
```bash
# Lint & fast offline unit tests (CI gate)
ruff check .
pytest -v

# Integration verification test suite (all 5 tools & LangGraph loop)
python -m tests.verify_system

# Retrieval benchmark evaluation (Hit@1, Hit@3, Hit@5, MRR)
python -m tests.evaluate_retrieval

# Trajectory & guardrail evaluation (20 scenarios, 100% target accuracy)
python -m tests.evaluate_agent_trajectories

# Concurrency & thread safety test
python -m tests.stress_test_concurrency
```

## 4. Key Directory & Code Map
- `agent/graph.py`: StateGraph definition and conditional edge router.
- `agent/nodes.py`: Agent reasoning node, system prompt, loop breaker logic.
- `agent/tools.py`: 5 domain tools (`carrier_sql_query`, `carrier_semantic_search`, `check_fmcsa_authority`, `freight_class_calculator`, `web_search`).
- `rag/reranker.py`: Two-stage neural cross-encoder with cosine fallback.
- `rag/retriever.py`: Hybrid SQLite + ChromaDB query abstraction.
- `scripts/seed_db.py`: Primary database generation and vector ingestion script.
- `utils/security.py`: Secret redaction and API-key placeholder validation helpers.
- `tests/test_unit.py`: Fast offline unit tests and mechanical guardrail checks.
- `app.py`: Streamlit frontend with token streaming and user Groq key override.
