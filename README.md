---
title: FreightIQ
emoji: 🚚
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# FreightIQ

Freight carrier query routing engine built with LangGraph. Resolves discrete constraints (states, equipment, safety ratings) via ~1.4 ms read-only SQLite queries and qualitative operational capabilities via hybrid FTS5 BM25 + dense vector retrieval with neural Cross-Encoder re-ranking.

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue?style=flat-square)](https://huggingface.co/spaces/yyouretoast/freightiq)
[![FreightIQ Verification CI](https://github.com/yyouretoast/freightiq/actions/workflows/verify.yml/badge.svg)](https://github.com/yyouretoast/freightiq/actions/workflows/verify.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

> **Live Demo:** [huggingface.co/spaces/yyouretoast/freightiq](https://huggingface.co/spaces/yyouretoast/freightiq)  
> **Repository:** [github.com/yyouretoast/freightiq](https://github.com/yyouretoast/freightiq)

<p align="center">
  <a href="docs/assets/demo_freightiq.mp4">
    <img src="docs/assets/demo_preview.gif" alt="FreightIQ 15-second animated demo showing SQL routing, hybrid Cross-Encoder re-ranking, and FMCSA safety gating" width="100%">
  </a>
</p>

<p align="center">
  <em>15s product demo: deterministic SQL routing (1.42 ms), hybrid ONNX Cross-Encoder re-ranking (0.781 MRR), and mandatory FMCSA safety gating.</em>
  <br>
  <sub><em>Click the preview for the <a href="docs/assets/demo_freightiq.mp4">HD MP4 (1.0 MB)</a> or try the <a href="https://huggingface.co/spaces/yyouretoast/freightiq">live interactive demo</a>.</em></sub>
</p>

---

## Table of Contents

- [Key Features](#key-features)
- [Overview & Query Routing Rationale](#overview--query-routing-rationale)
- [Architecture](#architecture)
- [Tools](#tools)
- [Retrieval Benchmarks](#retrieval-benchmarks)
- [Engineering Trade-offs & Limitations](#engineering-trade-offs--limitations)
- [Guardrails & Reliability Controls](#guardrails--reliability-controls)
- [Representative Routing Examples](#representative-routing-examples)
- [Verification Test Suite](#verification-test-suite)
- [Setup & Execution](#setup--execution)
- [Project Structure](#project-structure)
- [Design Documents](#design-documents)
- [Contributing](#contributing)
- [Maintainers](#maintainers)
- [License](#license)

---

## Key Features

- **Dual-Modality Query Routing** — Deterministic constraints resolved by read-only SQLite in ~1.4 ms; qualitative capabilities via hybrid FTS5 BM25 + dense ChromaDB retrieval, RRF-fused and neural Cross-Encoder re-ranked (**Hit@1 0.717 · MRR 0.781**; cosine fallback **26.4 ms**).
- **Five Domain Tools** — `carrier_sql_query`, `carrier_semantic_search`, `check_fmcsa_authority` (live USDOT compliance gating), `freight_class_calculator` (NMFC density tiers & exception rules), and `web_search` (Tavily → DuckDuckGo fallback).
- **Compliance-First Safety Gating** — Mandatory federal safety-rating enforcement (`FAIL — DO NOT DISPATCH` for unsatisfactory ratings); zero-row relaxation and fallback logic can never weaken safety or hazmat filters.
- **Agent Resilience** — Sibling-model failover with automated cooldown, turn-scoped loop breaker, 8-message context window, and bounded tool output — engineered against Groq free-tier rate limits and model hallucinated SQL.
- **Measured, Reproducible Validation** — Empirical retrieval benchmark (Hit@k / MRR), 20-case trajectory & guardrail audit, system integration suite, and SQLite-WAL concurrency stress test — all re-runnable in one command.
- **Deploy Anywhere** — Streamlit frontend with token streaming; runs locally with Groq/OpenAI/Ollama or out-of-the-box on Hugging Face Spaces (auto-synced from `main`).

---

## Overview & Query Routing Rationale
Commercial freight inquiries fall into two distinct retrieval categories:

- **Deterministic Relational Queries** (e.g., *"Find flatbed carriers in Ohio with a satisfactory safety rating"*):  
  Dense vector search approximates semantic similarity and can retrieve carriers in adjacent states or with missing certifications. These queries route to **SQLite**, where discrete constraints evaluate with 100% precision in ~1.4 ms (measured).

- **Qualitative Domain Queries** (e.g., *"Carriers specializing in perishable pharmaceutical cold chain with continuous monitoring"*):  
  Relational schemas cannot easily filter descriptive operational capabilities, equipment details, or specialized handling terms. These queries route to a **hybrid search pipeline** (FTS5 BM25 + dense ChromaDB embeddings fused via RRF and re-ranked with a neural Cross-Encoder).

Workflows are orchestrated via **LangGraph** using Groq (`qwen/qwen3.8-27b` with automatic failover to `openai/gpt-oss-120b`, OpenAI, or local Ollama).

Design details are documented in [ADR-001: SQL vs. Vector Routing](docs/adr/ADR-001-sql-vs-vector-routing.md).

---

## Architecture

```mermaid
flowchart TD
    subgraph Client ["Client Layer (app.py)"]
        User(["User Query"]) --> UI["Streamlit Frontend"]
        Output(["Rendered Response & Tool Telemetry"])
    end

    subgraph Orchestrator ["LangGraph State Machine (agent/graph.py)"]
        Agent["Agent Node (agent/nodes.py)
        • Model: Groq qwen/qwen3.8-27b (failover: gpt-oss-120b)
        • Guardrails: Loop Breaker & 8-Message Window"]
        
        Router{"Tool Call
        Required?"}
        
        ToolNode["Tool Execution Node (ToolNode)
        • Dispatches single-turn tool execution
        • Serializes outputs into ToolMessages"]

        Agent --> Router
        Router -- "Yes" --> ToolNode
        ToolNode -- "ToolMessage State Update" --> Agent
    end

    subgraph Tools ["Domain Tools (agent/tools.py)"]
        T1["carrier_sql_query"]
        T2["carrier_semantic_search"]
        T3["check_fmcsa_authority"]
        T4["freight_class_calculator
        (In-memory NMFC formula & rules)"]
        T5["web_search"]

        ToolNode --> T1
        ToolNode --> T2
        ToolNode --> T3
        ToolNode --> T4
        ToolNode --> T5
    end

    subgraph Backends ["Storage, Inference & External APIs"]
        DB[("SQLite carriers.db
        • WAL mode, file:?mode=ro
        • FTS5 BM25 virtual table")]

        Chroma[("ChromaDB Vector Store
        • all-MiniLM-L6-v2 embeddings")]

        Reranker["Cross-Encoder Reranker
        • Xenova/ms-marco-MiniLM-L-6-v2 (ONNX)
        • Cosine fallback"]

        FMCSA_API["FMCSA QCMobile API
        • Live USDOT REST endpoint"]

        Web_API["Search APIs
        • Tavily API / DuckDuckGo"]

        T1 -->|"Read-only SELECT (LIMIT 25)"| DB
        T2 -->|"1. Lexical BM25 (top-25)"| DB
        T2 -->|"2. Dense vector (top-30)"| Chroma
        T2 -->|"3. RRF Fusion (k=60) & Re-ranking"| Reranker
        T3 -->|"Live verification"| FMCSA_API
        T3 -.->|"Local fallback"| DB
        T5 -->|"Spot rates & corridor news"| Web_API
    end

    UI -->|"HumanMessage"| Agent
    Router -- "No (Synthesis)" --> Output
```

### Quick 30-Second Example

```text
> "Flatbed carriers in OH with a satisfactory safety rating"
  ↳ carrier_sql_query (1.42 ms · ?mode=ro · LIMIT 25) → exact matching rows

> "GDP pharma cold chain with continuous -20°F monitoring"
  ↳ carrier_semantic_search (FTS5 + ChromaDB → RRF → ONNX Cross-Encoder) → 0.781 MRR

> "Check FMCSA authority for USDOT 3129371"
  ↳ check_fmcsa_authority (QCMobile / local fallback) → FAIL — DO NOT DISPATCH
```

---

## Tools

### 1. `carrier_sql_query`
- Queries `data/carriers.db`.
- SQLite connection uses `file:DB?mode=ro` (read-only enforced at engine level).
- Rejects statements that do not start with `SELECT` or `WITH`.
- Enforces an upper bound by wrapping queries in `SELECT * FROM (...) AS _bounded_carriers LIMIT 25`.
- **Zero-row relaxation:** If a multi-clause `WHERE` statement returns 0 rows, the tool drops the last constraint, runs a fallback query (`LIMIT 5`), and returns alternative candidates with notice.

### 2. `carrier_semantic_search`
- Two-stage hybrid pipeline:
  1. Lexical retrieval via SQLite FTS5 inverted index (BM25) with regex tokenization and stop-word filtering.
  2. Dense vector retrieval via ChromaDB (`all-MiniLM-L6-v2`).
  3. Candidate fusion via Reciprocal Rank Fusion ($k=60$) over the top 25 lexical and top 30 dense results.
  4. Neural re-ranking of the top 15 fused candidates via ONNX Runtime (`fastembed`) `Xenova/ms-marco-MiniLM-L-6-v2` (falls back to dense cosine similarity if unavailable).

### 3. `check_fmcsa_authority`
- Queries the FMCSA QCMobile JSON REST API (`mobile.fmcsa.dot.gov/qc/services/carriers/`) using a USDOT number, parameterized via `FMCSA_WEB_KEY`.
- Evaluates legal entity registration, operating authority status (Active vs. Inactive/Revoked), and federal safety ratings (Satisfactory, Conditional, Unsatisfactory).
- Enforces compliance safety gating: immediately flags carriers with unsatisfactory safety ratings as `FAIL — DO NOT DISPATCH` and conditional carriers with `WARNING — Supervisory Review Required`.
- Local fallback: validates against internal database records if the public API times out, applying identical safety compliance gating. Directs brokers to SAFER for direct BMC-91X insurance filing checks.

### 4. `freight_class_calculator`
- Calculates shipment volume (`L * W * H / 1728`) and density (`Weight / Volume`).
- Maps density to standard NMFC tiers (Class 50 for $\ge 50$ lb/cu ft up to Class 500 for $< 1$ lb/cu ft).
- Evaluates exception rules (e.g., insulation fixed at Class 150 regardless of density).

### 5. `web_search`
- Retrieves spot market rates, fuel surcharges, and corridor updates.
- Primary provider: Tavily Search API. Secondary fallback: DuckDuckGo (`ddgs`).

---

## Retrieval Benchmarks

Evaluated against 500 commercial carrier profiles using 60 test queries in `tests/evaluate_retrieval.py`:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/retrieval_benchmark_dark.png">
    <img src="docs/assets/retrieval_benchmark.png" alt="FreightIQ Multi-Strategy Retrieval Benchmark" width="100%">
  </picture>
</p>

### Overall Metrics (60 Queries)

| Retrieval Strategy | Hit@1 | Hit@3 | Hit@5 | MRR | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SQLite Exact Query** *(Oracle Upper Bound)* | **1.000** | **1.000** | **1.000** | **1.000** | **1.42 ms** |
| **ChromaDB Base Vector** | 0.317 | 0.567 | 0.683 | 0.445 | 18.51 ms |
| **FTS5 Lexical Search (BM25)** | 0.467 | 0.583 | 0.667 | 0.535 | **5.52 ms** |
| **Reranked Search (Cosine Fallback)** | 0.317 | 0.567 | 0.700 | 0.449 | **26.40 ms** |
| **Reranked Hybrid (Cross-Encoder + RRF)** | **0.717** | **0.833** | **0.883** | **0.781** | 510.33 ms |

> *Latency column: per-query mean measured by `tests/evaluate_retrieval.py` on a local CPU workstation (warm singletons, 60 queries), exported in `data/benchmark_results.json`. Figures are hardware-dependent — re-run the benchmark to regenerate for your environment.*
>
> *Note on Oracle Baseline:* **SQLite Exact Query** executes ground-truth `case["sql"]` directly as an upper-bound reference; it does not evaluate NL-to-SQL or `carrier_sql_query` translation.

> *Note on Metrics:* Evaluated as Hit@k (Success@k), measuring whether at least one qualified carrier appears in the top-$k$ candidates. In freight dispatch routing, operators require top viable candidates rather than full database sweeps; with qualitative queries matching 18–163 carriers in the synthetic corpus, Hit@5 measures candidate discovery success.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/retrieval_latency_tradeoff_dark.png">
    <img src="docs/assets/retrieval_latency_tradeoff.png" alt="FreightIQ Retrieval Latency vs Accuracy Pareto Trade-Off" width="100%">
  </picture>
</p>

<details>
<summary><strong>View Stratified Breakdown by Query Category (Click to expand)</strong></summary>
<br>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/retrieval_stratified_categories_dark.png">
    <img src="docs/assets/retrieval_stratified_categories.png" alt="FreightIQ Stratified Retrieval Performance Across Query Categories" width="100%">
  </picture>
</p>

| Category | Description | Base Vector Hit@1 (MRR) | FTS5 BM25 Hit@1 (MRR) | Hybrid Cross-Encoder Hit@1 (MRR) |
| :--- | :--- | :---: | :---: | :---: |
| **Structured (20 queries)** | Hard attributes (state, safety rating, equipment) | 0.350 (0.508) | 0.650 (0.756) | **0.900 (0.942)** |
| **Qualitative (20 queries)** | Freight jargon, certifications, service capabilities (natural language) | 0.450 (0.568) | 0.600 (0.610) | **0.650 (0.727)** |
| **Multi-Constraint Hybrid (20 queries)** | Geographic/equipment filter + qualitative need | 0.150 (0.260) | 0.150 (0.239) | **0.600 (0.675)** |

</details>

### Key Findings
1. **Lexical Retrieval Impact:** FTS5 BM25 retrieves exact domain tokens at a fraction of neural-pipeline cost (~5.5 ms vs ~510 ms measured end-to-end), outperforming dense vector search on structured constraint terms.
2. **Consensus Ranking:** RRF ($k=60$) successfully balances lexical keyword recall with dense semantic breadth.
3. **Cross-Encoder Re-Ranking Impact:** Cross-encoder re-ranking increases **Overall Hit@1 from 0.317 to 0.717 (+126.2%)** and **MRR from 0.445 to 0.781 (+75.5%)** across the 60 benchmark queries.
4. **Pareto Trade-Off Justification:** As shown in Figure 2, deterministic relational queries resolve in ~1.4 ms (measured oracle baseline) with 1.000 MRR via SQLite, and cosine fallback executes in **26.4 ms** (11.4× faster after embedding reuse), avoiding unnecessary invocation of the ~510 ms neural cross-encoder pipeline.

---

## Engineering Trade-offs & Limitations
- **Cross-Encoder Compute Latency (~510 ms measured via ONNX Runtime)**: Cross-encoder scoring over the top-15 candidate pool (`fastembed` / ONNX Runtime) measured ~510 ms mean per query on a local CPU workstation (down from ~723 ms under PyTorch; vs ~1.4 ms SQLite oracle, ~5.5 ms FTS5 BM25, ~18.5 ms dense vector, and **~26.4 ms** cosine fallback after embedding reuse; see `data/benchmark_results.json`). Hardware-dependent: interactive single-query usage remains within conversational thresholds; batch retrieval requires GPU acceleration or earlier candidate pruning.
- **Multi-Constraint Semantic Falloff (0.600 Hit@1)**: When queries combine discrete attributes with free-form requirements (e.g., *"California flatbed carriers specializing in semiconductors"*), unranked dense and lexical search drop to 0.150 Hit@1, while the cross-encoder reaches 0.600 Hit@1 (0.800 Hit@5). Discrete constraints are routed to SQLite to avoid semantic approximation on structured terms (Figure 3).
- **Single-Vendor Sibling Failover**: Intra-provider failover switches between `qwen/qwen3.8-27b` and `openai/gpt-oss-120b` on Groq with an automated 5-minute recovery cooldown. This mitigates per-model rate limits and transient 503s, but account-level quota exhaustion affects both siblings. Production deployments can configure fallback providers (OpenAI or local Ollama).
- **Single-Turn Tool Binding (`parallel_tool_calls=False`)**: To prevent duplicate tool executions and fit within the 950-token output budget (Groq OTPM safety cap), models are configured with `parallel_tool_calls=False`. For multi-part queries, the agent executes the primary tool first and handles follow-up requests in subsequent turns.
- **Synthetic Evaluation Dataset**: 500 carrier profiles are generated deterministically to avoid publishing private carrier contact details while maintaining freight domain terminology (TWIC credentials, GDP cold chain, Moffett forklifts, RGN lowboys, Carrier Vector chillers). Risk distribution (20% conditional, 20% unsatisfactory) is intentionally elevated above real-world industry averages (<3%) to test safety rating compliance gating.
- **Groq Free-Tier Token Budgets (200k TPD)**: Free-tier Groq API accounts enforce daily token limits. FreightIQ mitigates this via automatic sibling failover (`qwen/qwen3.8-27b` $\leftrightarrow$ `openai/gpt-oss-120b`), tool output length bounding (12,000 characters), and turn-aligned 8-message context truncation.
- **SQLite Write Serialization**: SQLite in WAL mode provides lock-free concurrent reads, but writes are serialized. High-volume multi-user writes in enterprise production would necessitate PostgreSQL.
- **FMCSA Public API Availability & Compliance Gating**: Queries the FMCSA QCMobile JSON REST service. If external network timeouts occur or credentials are omitted, it falls back to internal demonstration registry records while strictly enforcing carrier safety ratings (rejecting unsatisfactory carriers). Direct BMC-91X insurance filing checks are redirected to SAFER.

---

## Guardrails & Reliability Controls

| Failure Mode | Control | Implementation |
| :--- | :--- | :--- |
| **SQL Mutation / Data Corruption** | Engine-level read-only URI + authorizer + timeout | Percent-encoded `file:DB?mode=ro`; `set_authorizer` blocks `PRAGMA`/`ATTACH`/blob DoS; 2.0s `set_progress_handler` deadline; `fetchmany()` cap; `SELECT`/`WITH` only |
| **FTS5 Syntax Crash on Special Characters** | Tokenizer & query sanitizer | `sanitize_fts5_query()` strips punctuation/stop words while preserving single-digit Hazmat codes |
| **Tool Loops & Thrashing** | Turn-scoped loop breaker | Detects duplicate consecutive calls and alternating ping-pong cycles ($A \to B \to A$); forces synthesis |
| **Context Window Exhaustion** | History sliding window & turn alignment | Truncates context to last 8 messages while walking back to ensure valid conversation turns |
| **Payload Bloat & SQL Truncation** | Tool output length bounding | Bounded at 12,000 characters with row-aware notes truncation (cleanly accommodates up to 25 candidate rows) |
| **API Socket Hang / Network Freeze** | Client-level request timeout | Enforced 30.0s hard socket timeout on `ChatGroq` and `ChatOpenAI` constructors |
| **Groq 429 Daily Quota Exhaustion** | Sibling model failover + cooldown | Automatically switches active inference between `qwen3.8-27b` and `gpt-oss-120b` with 5-minute self-healing recovery |
| **Zero-Row Relational Miss** | Constraint relaxation | Drops the last non-compliance `WHERE` constraint; strictly preserves safety/hazmat filters and skips compound `UNION`/`INTERSECT`/`EXCEPT` queries |
| **Prompt Injection / Jailbreak** | Grounding prompt & safety refusal | Rejects system prompt leaks; refuses hazardous cargo override directives |
| **Search API Unavailability** | Provider fallback | Tavily fails over to DuckDuckGo (`ddgs`) without throwing unhandled exceptions |
| **Cross-Encoder Weights Missing** | Metric fallback & cooldown retry | Dense cosine score calculation (vectorized NumPy scoring over dense vectors) with `_CROSS_ENCODER_FAILED_AT` 300s retry cooldown |
| **Database Concurrency & Drift** | SQLite WAL mode + FTS5 triggers | Real-time index sync triggers (`carriers_ai/ad/au`) + lock-free concurrent readers |

---

## Representative Routing Examples

| Routing Modality | Example Query | Active Path | Execution & Precision Rationale |
| :--- | :--- | :--- | :--- |
| **Deterministic Relational Filter** | *"Find flatbed carriers in Ohio with a satisfactory safety rating."* | `carrier_sql_query` | Evaluates discrete constraints (`hq_state = 'OH'`, `equipment_types`, `safety_rating`) in ~1.4 ms (measured oracle baseline) with exact matching, avoiding approximate nearest-neighbor errors on discrete attributes. |
| **Unstructured Domain Jargon** | *"Carriers specializing in perishable pharmaceutical cold chain with continuous temp monitoring."* | `carrier_semantic_search` | FTS5 BM25 + dense ChromaDB embeddings fused via RRF ($k=60$) and re-ranked with `Xenova/ms-marco-MiniLM-L-6-v2` via ONNX Runtime (`fastembed`, 0.727 MRR). |
| **Automated Zero-Row Relaxation** | *"Find carriers headquartered in Alaska with refrigerated units handling hazmat."* | `carrier_sql_query` | Zero rows match strict multi-clause conditions; tool preserves compliance/hazmat constraints and returns alternative candidates with notice. |
| **Federal Authority & Safety Gating** | *"Check the FMCSA operating authority and safety audit status for USDOT 3780770."* | `check_fmcsa_authority` | Queries the federal QCMobile REST service (or simulated demonstration registry fallback) to enforce mandatory compliance gating (`PASS`, `WARNING`, or `FAIL — DO NOT DISPATCH`). |
| **Deterministic NMFC Classification** | *"Calculate the freight class for a 1,200 lbs pallet measuring 48x48x48 inches."* | `freight_class_calculator` | Computes shipment density ($18.75\text{ lb/cu ft}$), maps to NMFC Class 70, and evaluates 3-word negation windows for commodity exceptions (e.g. insulation). |
| **Live Freight Market Intelligence** | *"What is the current average national dry van spot rate per mile in 2026?"* | `web_search` | Retrieves live spot market indices and corridor updates via Tavily API with automatic DuckDuckGo (`ddgs`) fallback. |

---

## Verification Test Suite

- ✅ **Offline Unit Tests & Lint** (`tests/test_unit.py` + `ruff`): **87 / 87 Passed** in ~2.9s (SQL safety/authorizer/timeout, failover TTL, UI secret redaction, fallback paths, doc-drift guards)
- ✅ **System Integration** (`tests/verify_system.py`): **6 / 6 Passed** (All 5 domain tools + LangGraph ReAct loop)
- ✅ **Agent Trajectory Audit** (`tests/evaluate_agent_trajectories.py`): **20 / 20 Passed** (Routing, prompt injections, safety bounds, loop breaker). Reproducible with clean API quota; per-case results exported to `data/trajectory_results.json`.
- ✅ **Retrieval Benchmark** (`tests/evaluate_retrieval.py`): **60 / 60 Evaluated** (Empirical ground truth across 5 retrieval strategies)
- ✅ **Concurrency Stress Test** (`tests/stress_test_concurrency.py`): **15 / 15 Passed** (Zero errors under concurrent SQLite WAL load)

<details>
<summary><strong>View Agent Routing Trajectory Matrix (20 evaluated cases — click to expand)</strong></summary>
<br>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/agent_trajectory_matrix_dark.png">
    <img src="docs/assets/agent_trajectory_matrix.png" alt="FreightIQ Agent Routing Trajectory & Guardrail Compliance Matrix" width="100%">
  </picture>
</p>

</details>

---

## Setup & Execution

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.11)
- LLM API key (Groq, OpenAI, or local Ollama)

### 2. Installation
```bash
git clone https://github.com/yyouretoast/freightiq.git
cd freightiq

# Using uv (matches CI)
uv sync --locked --extra dev

# Or using venv + pip
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -e ".[dev]"   # Runtime only: pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file from the template:
```bash
cp .env.example .env
```

| Variable | Required | Description | Default / Fallback |
| :--- | :---: | :--- | :--- |
| `LLM_PROVIDER` | No | Active inference provider (`groq`, `openai`, `ollama`) | `groq` |
| `GROQ_API_KEY` | Conditional | Groq API key (required when using Groq provider) | — |
| `OPENAI_API_KEY` | Conditional | OpenAI API key (required when using OpenAI provider) | — |
| `AGENT_MODEL` | No | Active model ID | `qwen/qwen3.8-27b` (failover: `openai/gpt-oss-120b`) |
| `MAX_OUTPUT_TOKENS` | No | Maximum token ceiling for model generation | `950` |
| `FMCSA_WEB_KEY` | No | FMCSA QCMobile API web key | Optional (live check requires key, otherwise falls back to verified internal DB) |
| `TAVILY_API_KEY` | No | Tavily Search API key for freight market intelligence | Falls back to DuckDuckGo (`ddgs`) |
| `LANGCHAIN_TRACING_V2` | No | Enable LangSmith distributed execution tracing | `false` |
| `LANGCHAIN_API_KEY` | No | LangSmith API key for trace ingestion | — |
| `LANGCHAIN_PROJECT` | No | Target LangSmith project workspace | `FreightIQ-Agent` |

### 4. Database Seeding
```bash
python scripts/seed_db.py                    # Seed if not already populated
python scripts/seed_db.py --force            # Force re-seed SQLite database & ChromaDB vector index
python scripts/seed_db.py --regenerate-data  # Regenerate synthetic dataset profiles from scratch
```
Populates 500 carrier profiles in `data/carriers.db` (with real-time FTS5 triggers) and builds `data/chroma_db`.

### 5. Running the Application
```bash
streamlit run app.py
```

### 6. Running Tests
```bash
# Lint & fast offline unit suite
ruff check .
pytest -v

# Run integration tests
python -m tests.verify_system

# Run retrieval benchmark
python -m tests.evaluate_retrieval

# Run trajectory & guardrail audit
python -m tests.evaluate_agent_trajectories

# Run concurrency stress test
python -m tests.stress_test_concurrency
```

### 7. Observability & Tracing (LangSmith)
FreightIQ has native LangSmith distributed tracing pre-integrated via LangGraph. When `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are present in your environment, execution traces are automatically streamed to LangSmith:
- Complete LangGraph ReAct trajectories (agent $\leftrightarrow$ tool state loops).
- Tool inputs, serialized outputs, and execution latencies.
- Token counts, prompt formatting, and sibling model failover events.
- Zero-code activation: runs directly via standard LangChain telemetry handlers.

---

## Project Structure

```text
freightiq/
├── .github/
│   ├── dependabot.yml             # Weekly grouped dependency updates
│   └── workflows/                 # CI/CD & Automated Mirroring
│       ├── verify.yml             # Test verification suite
│       └── sync_to_hf.yml         # Automated Hugging Face Spaces sync
├── agent/                         # Agent orchestration
│   ├── graph.py                   # LangGraph definition & conditional edges
│   ├── models.py                  # Multi-provider LLM factory & failover
│   ├── nodes.py                   # Reasoning node, guardrails, loop breaker
│   ├── state.py                   # AgentState schema
│   └── tools.py                   # 5 domain tools
├── docs/
│   ├── adr/                       # Architecture Decision Records (ADR-001 to 004)
│   └── assets/                    # Light/dark benchmark figures & 15s demo media
├── rag/                           # Data storage & retrieval
│   ├── generate_carriers.py       # 500-profile dataset generator
│   ├── setup_sqlite.py            # SQLite & FTS5 table initialization
│   ├── ingest_chroma.py           # ChromaDB dense vector indexing
│   ├── retriever.py               # Hybrid retriever (FTS5 BM25 + ChromaDB RRF)
│   ├── reranker.py                # Cross-Encoder with cosine fallback
│   └── utils.py                   # Text formatting & sanitization
├── scripts/
│   ├── generate_benchmark_chart.py # Retrieval benchmark chart generator
│   └── seed_db.py                 # Primary database seeder
├── tests/
│   ├── test_unit.py               # Offline unit & guardrail test suite (87 tests)
│   ├── verify_system.py           # Integration smoke test
│   ├── evaluate_retrieval.py      # 60-query retrieval benchmark
│   ├── evaluate_agent_trajectories.py # 20-case trajectory & guardrail test
│   └── stress_test_concurrency.py # SQLite concurrency test
├── utils/
│   ├── locks.py                   # Thread-safe concurrency locks
│   └── security.py                # Secret redaction & API-key validation
├── app.py                         # Streamlit UI
├── Dockerfile                     # Optional self-hosted/fallback container
├── config.py                      # Global configuration
├── AGENTS.md                      # Operational guidelines for AI coding agents
├── DATA.md                        # Dataset schema & provenance
├── SECURITY.md                    # Vulnerability reporting policy
├── pyproject.toml                 # Package configuration
├── requirements.txt               # Runtime dependencies (synced with pyproject.toml)
└── uv.lock                        # Reproducible dependency lockfile
```

---

## Design Documents

- [DATA.md](DATA.md): Relational schema, JSON array types, and data generation details.
- [ADR-001: SQL vs. Vector Routing](docs/adr/ADR-001-sql-vs-vector-routing.md): Rationale for dual-modality query separation.
- [ADR-002: Neural Cross-Encoder Re-Ranking](docs/adr/ADR-002-neural-cross-encoder-reranking.md): Re-ranking candidate pool design and fallbacks.
- [ADR-003: Hybrid FTS5 BM25 + Vector Fusion](docs/adr/ADR-003-hybrid-fts5-bm25-rrf-fusion.md): Lexical-dense fusion mechanics.
- [ADR-004: Dual Web Search Fallbacks](docs/adr/ADR-004-dual-web-search-fallbacks.md): Multi-tier search engine integration.

---

## Contributing

Contributions are welcome:

1. Fork and branch from `main`.
2. Follow the lint/style configuration in [pyproject.toml](pyproject.toml) (`ruff`).
3. Run the [Verification Test Suite](#verification-test-suite) commands and include their output in the PR.
4. Database population must remain idempotent via `scripts/seed_db.py` — no non-standard SQLite initialization (see [AGENTS.md](AGENTS.md)).

For bug reports and questions, open a [GitHub issue](https://github.com/yyouretoast/freightiq/issues). Full contribution details live in [CONTRIBUTING.md](CONTRIBUTING.md); participants are expected to uphold the [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Maintainers

- [@yyouretoast](https://github.com/yyouretoast) — FreightIQ Engineering Team

---

## License

MIT License. See [LICENSE](LICENSE) for details.
