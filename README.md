# ⚡ DistillAI — Autonomous AI Signal & News Agent

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-14B8A6?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-0D9488?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/vector_store-ChromaDB-11161F?style=flat-square)](https://www.trychroma.com/)
[![vLLM](https://img.shields.io/badge/serving-vLLM_2xT4-2DD4BF?style=flat-square)](https://github.com/vllm-project/vllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-14B8A6.svg?style=flat-square)](LICENSE)

**DistillAI** is a self-hosted, autonomous AI signal aggregation, distillation, and grounded RAG system. It ingests updates in parallel across **30 active sources spanning 12 platforms**, filters out hype with a dual-tier **LangGraph** pipeline, adapts continuously to 👍/👎 feedback via a **Semantic Persona + vector centroid boost**, and verifies quality with a **4-Pillar Native Evaluation Engine**.

![DistillAI Signal Feed](docs/screenshots/signal_feed.jpg)

---

## Key Capabilities

- **Multi-Platform Signal Ingestion:** Parallel fetching across **arXiv**, **NeurIPS/ICML (OpenAlex)**, **GitHub**, **Hugging Face (Daily Papers, Models, Blog)**, **AI News** (TechCrunch, The Decoder, VentureBeat, MIT Tech Review), **Google News**, **Medium**, **Substack**, **LinkedIn Pulse**, **Reddit**, **Hacker News**, and **Indian Sovereign AI** (BharatGen, Sarvam AI, AIM).
- **System-1 / System-2 LangGraph Pipeline:** Semantic deduplication in ChromaDB (`cosine`) → System-1 relevance & research-depth grading → System-2 fact-grounded distillation & canonical topic tagging → optional self-eval critique loop → SQLite WAL + ChromaDB persistence.
- **Closed-Loop Personalization:** Silent 👍/👎 feedback updates source trust scores, computes recency-decayed like/dislike embedding centroids for future scoring, and auto-synthesizes editable **Semantic Persona Rules** every 5 votes.
- **3-Layer Grounded Conversational RAG (`Ask DistillAI`):** Multi-turn coreference query rewriting → cosine distance gate → pre-generation `GroundedGate` answerability check → zero-temperature cited generation → post-generation `GroundednessCheck` verifier. Out-of-scope coding, trivia, and prompt-injection queries are automatically blocked.
- **Dynamic Topic Clustering & Canonicalization:** Deterministic alias normalization merges fragmented tags (e.g., `llm`, `Large Language Models`, `MoE`, `vLLM`) into clean, clickable topic cards with resource-type counts (`Paper`, `Model`, `Repo`, `News`, `Blog`, `Discussion`).
- **Background Sync Scheduler & Zero-Cost Serving:** Built-in thread-safe `SyncScheduler` (`Off`, `Daily`, `Weekly`, `Monthly`) plus a turnkey Kaggle `2× T4` **vLLM** server with Data Parallelism (`DP=2`), CUDA Graphs, prefix caching, N-gram speculative decoding, and Cloudflare tunnel telemetry.
- **Production 4-Pillar Evaluation Engine:** Runs against a version-controlled 60-test-case golden dataset (`config/eval_golden.json`) inside an isolated temporary SQLite/ChromaDB sandbox with decoupled **SUT vs. Independent Judge** providers, batched free-tier judging, and SQLite regression tracking.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["12 Platforms · 30 Active Sources"]
        S1["arXiv · OpenAlex · HF Papers"]
        S2["GitHub · HF Models · BharatGen · Sarvam"]
        S3["AI News · Google News · Substack · Medium · Reddit · HN"]
    end

    subgraph Pipeline["LangGraph Ingestion Pipeline"]
        F["FeedIngestor<br/>(Parallel + arXiv Throttle)"] --> D["Dedup Node<br/>(Chroma Cosine)"]
        D -->|Unique| G["System-1 Grader<br/>(Persona + Centroid Boost)"]
        G -->|Score >= Threshold| DS["System-2 Distiller<br/>(Grounded Brief + Canonical Tags)"]
        DS --> SE["Optional Self-Eval Loop"]
        SE --> P["Persist Node"]
    end

    subgraph Storage["Local Storage (Thread-Safe)"]
        DB[("SQLite WAL<br/>items · sources · meta · eval_runs")]
        VS[("ChromaDB Cosine<br/>distilled_items · feedback_memory<br/>Auto HNSW Self-Heal")]
    end

    subgraph App["Streamlit UI & Agents"]
        UI["Feed · Topics · Sources · Settings"]
        RAG["GroundedRAGAgent<br/>(3-Layer Guardrails)"]
        EVAL["4-Pillar EvalSuite<br/>(Isolated Temp Sandbox)"]
        SCH["SyncScheduler Daemon"]
    end

    Sources --> F
    P --> DB
    P --> VS
    DB <--> UI
    VS <--> RAG
    DB <--> RAG
    UI -->|Votes & Persona| DB
    UI -->|Feedback Vectors| VS
    SCH --> F
    EVAL --> DB
```

---

## Interface Walkthrough

### Grounded Conversational RAG (`Ask DistillAI`)
Multi-turn Q&A strictly constrained to retrieved feed items with source citations and 3-layer hallucination blocking.

![Ask DistillAI RAG](docs/screenshots/ask_rag.jpg)

### Dynamic Topic Clusters
Canonicalized topics sorted by signal volume with resource-type breakdowns and instant feed drill-down.

![Dynamic Topics Grid](docs/screenshots/topics.jpg)

### Source Management & Health Checks
Per-platform feed toggles, adaptive trust bars driven by user feedback, and one-click endpoint diagnostics.

![Sources Management](docs/screenshots/sources.jpg)

### Sync Scheduler, Provider Routing & Keyword Controls
Configure `SyncScheduler`, switch between `kaggle_vllm`, `gemini`, and `openrouter`, tune ranking weights, and define boost/block keywords.

| Agent Sync, Schedule & Model Tuning | Topic Filtering & Keyword Rules |
| :---: | :---: |
| ![Sync & Tuning Settings](docs/screenshots/settings_sync.jpg) | ![Topics & Keywords Settings](docs/screenshots/settings_kwords.jpg) |

---

## Production 4-Pillar Evaluation Suite

Evaluates the entire stack in an isolated temporary sandbox without polluting live data, decoupling the **System Under Test (SUT)** from the **Independent Judge** to prevent self-preference bias.

![Production 4-Pillar Evaluation Suite](docs/screenshots/eval_suite.jpg)

### Verified Benchmark Snapshot (`Run #6` · Quick Eval Mode)

> **SUT:** `kaggle_vllm` (`Qwen/Qwen3-8B-AWQ`) · **Independent Judge:** `gemini` (`gemma-4-26b-a4b-it`) · **Total Runtime:** `44.77s`

| Pillar | Scope | Key Metrics Observed |
| :--- | :--- | :--- |
| **1. Retrieval & Dedup** *(0 LLM calls)* | 14 graded IR queries + 12 paraphrase/distinct pairs | **Recall@5:** `98%` · **NDCG@5:** `0.978` · **Dedup F1:** `91%` |
| **2. Ingestion Classifier (System-1)** | Signal vs. PR/clickbait/fluff separation | **Classification F1:** `100%` |
| **3. Distillation Quality (System-2)** | Atomic claim verification + canonical tagging | **Claim Faithfulness:** `100%` |
| **4. Grounded RAG & Red-Team** | Single-turn, multi-turn coreference & adversarial refusals | **RAG Pass Rate:** `100%` · **Out-of-Scope Refusal:** `100%` |

---

## Self-Hosted Kaggle `2× T4` vLLM Serving

`serving/kaggle/vllm_server.py` launches an OpenAI-compatible vLLM server on free Kaggle dual-T4 GPUs with a live Prometheus + `nvidia-smi` HTML dashboard and auto-restarting Cloudflare tunnel.

![Kaggle vLLM Telemetry Dashboard](docs/screenshots/kaggle_vllm_server.jpg)

Observed production session telemetry (`Qwen/Qwen3-8B-AWQ`, `DP=2`, CUDA Graphs, N-Gram Speculative Decoding):

- **Stability:** `11h 15m` continuous uptime, `0` tunnel restarts, `0` KV cache preemptions
- **Throughput & Latency:** `275.1 tok/s` peak generation · `356 ms` avg TTFT · `33.8 ms` avg TPOT
- **Efficiency:** `43.8%` prefix cache hit rate · `9.5%` peak KV cache occupancy across `1,475` completed requests (`574k` input / `193k` output tokens)

---

## Project Structure

```text
distillAI_news_agent/
├── .streamlit/config.toml           # Dark-black & teal Streamlit theme
├── config/
│   ├── app.toml                     # Paths, agent limits, LLM defaults, ranking weights
│   ├── sources.toml                 # 30 sources across 12 supported platforms
│   ├── topics.toml                  # Stop tags, category hints, canonical topic aliases
│   └── eval_golden.json             # Versioned 60-case golden evaluation dataset
├── serving/kaggle/
│   └── vllm_server.py               # Dual-T4 vLLM launcher + live telemetry dashboard
├── src/
│   ├── distillai/
│   │   ├── config.py                # TOML config loader
│   │   ├── models.py                # Pydantic structured-output schemas & ItemState
│   │   ├── llm/factory.py           # Kaggle vLLM / Gemini / OpenRouter router + 429 backoff
│   │   ├── ingestion/fetcher.py     # Parallel multi-platform feed & API ingestor
│   │   ├── storage/
│   │   │   ├── sqlite_store.py      # Thread-safe SQLite WAL store + eval_runs history
│   │   │   ├── vector_store.py      # ChromaDB cosine store + HNSW self-healing
│   │   │   └── repository.py        # Ranking engine, feedback loop & topic canonicalization
│   │   ├── agents/
│   │   │   ├── pipeline.py          # LangGraph dedup → grade → distill → self-eval → persist
│   │   │   ├── rag.py               # 3-layer grounded conversational RAG agent
│   │   │   └── scheduler.py         # Non-blocking background SyncScheduler daemon
│   │   └── evaluation/
│   │       ├── metrics.py           # Pure-Python Recall@k, Prec@k, F1@k, MRR, NDCG@k, ROC-AUC
│   │       └── suite.py             # 4-pillar sandboxed evaluation suite & CLI
│   └── frontend/
│       ├── app.py                   # Streamlit entrypoint & cached service container
│       ├── styles.py                # Qdrant-inspired dark-teal CSS
│       ├── components/              # Sidebar navigation & signal cards
│       └── views/                   # Feed, Ask DistillAI, Topics, Sources, Settings
├── project_sanity.sh                # Ruff lint/format + mypy + TOML + smoke checks
├── git_push.sh                      # Sanity-gated commit & push helper
└── pyproject.toml                   # Package metadata, dependencies & tool config
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone [https://github.com/harshad-inarkar/distillAI_news_agent.git](https://github.com/harshad-inarkar/distillAI_news_agent.git)
cd distillAI_news_agent
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Set at least one provider in `.env`:

```env
LLM_PROVIDER=kaggle_vllm

# Kaggle vLLM (copied from serving/kaggle/vllm_server.py dashboard)
KAGGLE_FAST_URL=[https://your-tunnel.trycloudflare.com/v1](https://your-tunnel.trycloudflare.com/v1)
KAGGLE_SMART_URL=[https://your-tunnel.trycloudflare.com/v1](https://your-tunnel.trycloudflare.com/v1)
KAGGLE_FAST_MODEL=Qwen/Qwen3-8B-AWQ
KAGGLE_SMART_MODEL=Qwen/Qwen3-8B-AWQ
KAGGLE_API_KEY=kaggle-demo-key

# Optional Cloud Providers (also usable as independent Eval Judge)
GEMINI_API_KEY=
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
GEMINI_SMART_MODEL=gemini-3.8-flash

OPENROUTER_API_KEY=
OPENROUTER_FAST_MODEL=nvidia/nemotron-3.5-lightning:free
OPENROUTER_SMART_MODEL=google/gemma-4-26b-a4b-it:free

# Optional: raises GitHub Search API rate limit
GITHUB_TOKEN=
```

### 3. Launch DistillAI

```bash
streamlit run src/frontend/app.py
```

Open **Settings → Sync & Tuning** and click **Run Agent Sync** to populate your feed and vector index.

---

## CLI & Quality Checks

### Run Evaluations from CLI

```bash
# Offline Retrieval & Dedup IR metrics only (0 LLM calls, ~1s)
distillai-eval --pillars retrieval

# Full 4-pillar evaluation with decoupled SUT and Judge
distillai-eval --pillars all --sut kaggle_vllm --judge gemini

# Output compact JSON summary without saving to SQLite
distillai-eval --pillars retrieval classification --no-save --json
```

### Code Quality & Config Sanity

```bash
./project_sanity.sh
```

Runs `ruff check --fix`, `ruff format`, `mypy`, TOML config validation, and an `AppConfig` / `LLMFactory` smoke test.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.