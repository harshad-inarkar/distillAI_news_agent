<div align="center">

# DistillAI

**A self hosted agent that reads the AI firehose, keeps the signal, and answers only from facts it has verified.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-14B8A6?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-0D9488?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/vector_store-ChromaDB-11161F?style=flat-square)](https://www.trychroma.com/)
[![vLLM](https://img.shields.io/badge/serving-vLLM_2xT4-2DD4BF?style=flat-square)](https://github.com/vllm-project/vllm)
[![Streamlit](https://img.shields.io/badge/ui-Streamlit-0F766E?style=flat-square)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-14B8A6.svg?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Architecture](#architecture) · [Results](#evaluation) · [Serving](#free-gpu-serving-on-kaggle) · [Configuration](#configuration) · [Docs](#documentation)

<img src="docs/images/signal_feed.png" alt="DistillAI Signal Feed" width="860">

</div>

## Overview

AI news is spread over dozens of sites, full of repeats and hype, and too large to read by hand. DistillAI collects updates from **30 sources across 12 platforms**, removes duplicates, scores each item, and writes a short summary of the ones worth reading. It learns from thumbs up and thumbs down votes. A chat page answers questions only from the items it has stored, and it refuses everything else.

The language model runs for free on two Kaggle T4 GPUs. Feeds, votes and vectors stay on your own machine.

| 30 | 98% | 100% | 100% | $0 |
| :---: | :---: | :---: | :---: | :---: |
| sources, 12 platforms | Recall@5 | claim faithfulness | out of scope refusal | serving cost |

> Results come from run #6 in Quick Eval mode on a 60 case golden set. See [Evaluation](#evaluation) for scope and limits.

## Features

| Area | What it does |
| :--- | :--- |
| **Ingestion** | Parallel fetch from arXiv, NeurIPS and ICML (OpenAlex), GitHub, Hugging Face, AI news sites, Google News, Medium, Substack, LinkedIn, Reddit, Hacker News and Indian sovereign AI labs. |
| **Two tier pipeline** | A LangGraph flow that removes duplicates, grades relevance with a fast model, then distills only strong items with a deeper model. |
| **Personalization** | Votes update source trust and like and dislike vectors. Editable persona rules are rewritten every 5 votes. |
| **Grounded chat** | Ask DistillAI passes three guardrails before it answers, and it cites its sources. |
| **Topics** | Free form tags are mapped to clean canonical topics, with counts per resource type. |
| **Scheduler** | A background thread syncs daily, weekly or monthly, or stays off. |
| **Model router** | One interface for Kaggle vLLM, Gemini and OpenRouter, with retry and backoff on rate limits. |
| **Evaluation** | A four pillar suite on a versioned 60 case dataset, run in a temporary sandbox with a separate judge model. |

## Quick start

### Requirements

- Python 3.12 or later and about 8 GB of RAM
- One model backend: a Kaggle account (free GPUs), a Google AI Studio key, or an OpenRouter key
- Optional: a GitHub token, which raises the GitHub search rate limit

### 1. Install

```bash
git clone https://github.com/harshad-inarkar/distillAI_news_agent.git
cd distillAI_news_agent
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
```

Set at least one provider in `.env`. Kaggle vLLM is the default. Gemini and OpenRouter are optional and sit in the same file, so you can switch from **Settings** without editing it again.

```env
LLM_PROVIDER=kaggle_vllm

# Kaggle vLLM (copy the URL from the notebook dashboard)
KAGGLE_FAST_URL=https://your-tunnel.trycloudflare.com/v1
KAGGLE_SMART_URL=https://your-tunnel.trycloudflare.com/v1
KAGGLE_FAST_MODEL=Qwen/Qwen3-8B-AWQ
KAGGLE_SMART_MODEL=Qwen/Qwen3-8B-AWQ
KAGGLE_API_KEY=kaggle-demo-key

# Google Gemini (optional, also used as the evaluation judge)
GEMINI_API_KEY=
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
GEMINI_SMART_MODEL=gemini-3.8-flash

# OpenRouter (optional free tier fallback)
OPENROUTER_API_KEY=
OPENROUTER_FAST_MODEL=nvidia/nemotron-3.5-lightning:free
OPENROUTER_SMART_MODEL=google/gemma-4-26b-a4b-it:free

# GitHub token (optional, raises the Search API rate limit)
GITHUB_TOKEN=
```

No GPU yet? Set `LLM_PROVIDER=gemini` and add `GEMINI_API_KEY`, or follow [Free GPU serving on Kaggle](#free-gpu-serving-on-kaggle).

### 3. Run

```bash
streamlit run src/frontend/app.py
```

Open **Settings, then Sync and Tuning**, and click **Run Agent Sync** to fill the feed and the vector index.

## Architecture

<img src="docs/images/arch.png" alt="DistillAI system architecture" width="900">

### Pipeline

<img src="docs/images/pipeline.png" alt="DistillAI pipeline and feedback loop" width="900">

| Step | What happens |
| :--- | :--- |
| **Dedup** | Nearest stored title in ChromaDB. A cosine distance below 0.22 drops the item. |
| **Grade** | Fast model, 350 tokens. Prompt includes persona rules, similar past votes and a centroid boost. Score is blended with source trust. |
| **Distill** | Smart model, 900 tokens. Fact only bullets, a "why it matters" line and 2 to 3 canonical tags. |
| **Self check** | Optional faithfulness check. A failure sends a critique back to Distill, up to 2 retries. |
| **Save** | One write to SQLite and ChromaDB. |

### Grounded chat

| Layer | Check | If it fails |
| :--- | :--- | :--- |
| **1. Retrieval gate** | Top 5 matches within cosine distance 0.72 | Refuse, no model call |
| **2. Answerability gate** | A fast model reads the documents and the question | Refuse before writing |
| **3. Cited draft and verifier** | Zero temperature draft, then every claim is checked against the sources | Block and show the flagged claim |

Follow up questions are rewritten into standalone queries using the last 4 turns.

## Screenshots

<table>
  <tr>
    <td width="50%"><b>Ask DistillAI</b><br>Grounded answers with citations<br><img src="docs/images/ask_rag.png" alt="Ask DistillAI"></td>
    <td width="50%"><b>Topics</b><br>Canonical clusters with counts<br><img src="docs/images/topics.png" alt="Topics"></td>
  </tr>
  <tr>
    <td width="50%"><b>Sources</b><br>Toggles, trust bars, health checks<br><img src="docs/images/sources.png" alt="Sources"></td>
    <td width="50%"><b>Settings</b><br>Scheduler, provider, tuning<br><img src="docs/images/settings_sync.png" alt="Settings"></td>
  </tr>
</table>

## Evaluation

Each run builds a temporary SQLite and ChromaDB sandbox, loads `config/eval_golden.json` (60 cases), and deletes everything afterward. Live data is never touched. The system under test and the judge are chosen separately, so a model does not grade itself.

<img src="docs/images/eval_suite.png" alt="Evaluation suite" width="860">

### Run #6 (Quick Eval mode)

System under test: `kaggle_vllm` (`Qwen/Qwen3-8B-AWQ`). Judge: `gemini` (`gemma-4-26b-a4b-it`). Total time: 44.77 s.

| Pillar | Scope | Result |
| :--- | :--- | :--- |
| **1. Retrieval and dedup** (no model calls) | 14 graded queries, 12 paraphrase and distinct pairs | Recall@5 **98%**, NDCG@5 **0.978**, Dedup F1 **91%** |
| **2. Ingestion classifier** | Signal versus PR, clickbait and fluff | F1 **100%** |
| **3. Distillation quality** | Atomic claim checks and canonical tags | Claim faithfulness **100%** |
| **4. Grounded RAG and red team** | Single turn, multi turn and adversarial cases | Pass rate **100%**, out of scope refusal **100%** |

> **Scope note.** The golden set has 60 cases and Quick Eval runs a smaller sample. Perfect scores show the system passes this set, not that it is flawless on all inputs.

## Free GPU serving on Kaggle

`serving/kaggle/vllm_server.py` starts an OpenAI compatible vLLM server on a free dual T4 notebook, with a live dashboard and a Cloudflare tunnel that restarts itself.

1. Create a Kaggle notebook, choose **GPU T4 x2**, and turn on **Internet**.
2. Paste the contents of `serving/kaggle/vllm_server.py` into one cell and run it.
3. Wait 2 to 3 minutes for install, model download and tunnel setup.
4. Copy the base URL from the dashboard into `KAGGLE_FAST_URL` and `KAGGLE_SMART_URL`. The URL changes every session.

<img src="docs/images/kaggle_vllm_server.png" alt="Kaggle vLLM dashboard" width="560">

Settings: `Qwen/Qwen3-8B-AWQ`, data parallelism (`DP=2`), CUDA graphs, prefix caching, n gram speculative decoding.

| Measure | Observed |
| :--- | :--- |
| Uptime | 11 h 15 min, 0 tunnel restarts, 0 preemptions |
| Throughput | 275.1 tokens per second peak |
| Latency | 356 ms first token, 33.8 ms per token |
| Cache | 43.8% prefix hit rate, 9.5% peak KV use |
| Volume | 1,475 requests, 574k tokens in, 193k out |

## Configuration

### Environment variables

| Variable | Purpose | Default or example |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | Active provider | `kaggle_vllm`, `gemini` or `openrouter` |
| `KAGGLE_FAST_URL`, `KAGGLE_SMART_URL` | vLLM base URLs from the dashboard | `https://your-tunnel.trycloudflare.com/v1` |
| `KAGGLE_FAST_MODEL`, `KAGGLE_SMART_MODEL` | Served model | `Qwen/Qwen3-8B-AWQ` |
| `KAGGLE_API_KEY` | Key the server expects | `kaggle-demo-key` |
| `GEMINI_API_KEY` | Google AI Studio key, also used for the judge | empty |
| `GEMINI_FAST_MODEL`, `GEMINI_SMART_MODEL` | Gemini models | `gemini-3.5-flash-lite`, `gemini-3.8-flash` |
| `OPENROUTER_API_KEY` | OpenRouter key | empty |
| `OPENROUTER_FAST_MODEL`, `OPENROUTER_SMART_MODEL` | Free tier fallback models | `nvidia/nemotron-3.5-lightning:free`, `google/gemma-4-26b-a4b-it:free` |
| `GITHUB_TOKEN` | Raises the GitHub search rate limit | optional |

### Config files

| File | Controls |
| :--- | :--- |
| `config/app.toml` | Paths, agent limits, model defaults, ranking weights |
| `config/sources.toml` | The 30 sources, their adapters and starting trust |
| `config/topics.toml` | Stop tags, category hints and canonical topic aliases |
| `config/eval_golden.json` | The versioned 60 case evaluation set |

## Command line

```bash
# Retrieval and dedup only, no model calls, about 1 second
distillai-eval --pillars retrieval

# Full four pillar run with separate system under test and judge
distillai-eval --pillars all --sut kaggle_vllm --judge gemini

# Compact JSON output, nothing saved to SQLite
distillai-eval --pillars retrieval classification --no-save --json

# Lint, format, type check, config validation and smoke test
./project_sanity.sh
```

## Project structure

```text
distillAI_news_agent/
├── config/                      app.toml, sources.toml, topics.toml, eval_golden.json
├── serving/kaggle/vllm_server.py    vLLM launcher and live dashboard
├── src/
│   ├── distillai/
│   │   ├── config.py, models.py     config loader, Pydantic schemas
│   │   ├── llm/factory.py           provider router with retry and backoff
│   │   ├── ingestion/fetcher.py     parallel multi platform ingestor
│   │   ├── storage/                 sqlite_store, vector_store, repository
│   │   ├── agents/                  pipeline, rag, scheduler
│   │   └── evaluation/              metrics, suite
│   └── frontend/                    Streamlit app, styles, components, views
├── docs/                        images, project report, presentation deck
├── project_sanity.sh            lint, format, types, smoke checks
├── git_push.sh                  checks, then commit and push
└── pyproject.toml               package metadata and tool config
```

## Documentation

- [Technical project report](docs/DistillAI_report.pdf): design, implementation, replication steps and results
- [Presentation deck](docs/DistillAI_deck.html) and [PDF version](docs/DistillAI_deck.pdf)

## Limitations and roadmap

**Known limits**

- Single user. SQLite allows one writer, and votes and persona rules are not split by user.
- Retrieval is dense vectors only, so exact model names can be missed.
- Kaggle sessions are temporary, so the tunnel URL must be updated each time. Free tiers have quotas.

**Planned**

- Multiple users, with PostgreSQL and pgvector
- Daily or weekly email digests from the scheduler
- Hybrid retrieval (BM25 plus dense) with reranking
- Serving comparison across SGLang, TensorRT-LLM and llm-d
- Voice input and spoken briefings, including Indian languages

## Contributing

Issues and pull requests are welcome. Run `./project_sanity.sh` before you open a pull request. It must pass cleanly.

## License

Released under the [MIT License](LICENSE).
