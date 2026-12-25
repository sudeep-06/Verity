<div align="center">

# Verity

### Corrective RAG agent — answers that check their own work

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Providers](https://img.shields.io/badge/Providers-OpenAI%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20OpenRouter%20%C2%B7%20more-0071E3)](https://github.com/sudeep-06/Verity-Corrective_RAG#providers)
[![Storage](https://img.shields.io/badge/Storage-SQLite%20%2F%20PostgreSQL-336791)](https://www.sqlalchemy.org/)

</div>

## Overview

**Verity** is a corrective RAG (Retrieval-Augmented Generation) app built with Streamlit. It adds feedback and recovery steps to a normal retrieve-and-generate pipeline:

1. Retrieve candidate passages from your indexed sources.
2. Grade every passage for relevance with your answer model.
3. If local evidence is weak, rewrite the question for search.
4. Search the web with OpenRouter Web Search, Tavily or DuckDuckGo.
5. Write a grounded answer with numbered citations and show the full workflow trace.

The app is **provider-agnostic**. Answers, embeddings and web search each have their own provider setting, so you can mix vendors freely. Storage is SQLAlchemy-backed: SQLite works out of the box and PostgreSQL (Neon, Supabase, and others) keeps data across deployments. No separate vector server is needed.

## Features

- **Self-grading retrieval** — every retrieved passage is graded `yes` or `no`; clear mismatches are filtered out.
- **Query rewrite and web fallback** — weak local evidence triggers a search-optimized question and web search, then a grounded answer.
- **Bring your own provider** — OpenRouter, OpenAI, Anthropic Claude, Google Gemini, Groq, Mistral, DeepSeek, xAI, Together, Ollama or a custom OpenAI-compatible URL.
- **Flexible embeddings** — built-in offline embedder (no API key), OpenAI, Google, OpenRouter, Mistral or Ollama.
- **Flexible web search** — OpenRouter Web Search, Tavily (API key optional, keyless mode supported), DuckDuckGo (no key, best effort) or Off.
- **One-key default** — OpenRouter for answers and web search plus the built-in embedder. Only an OpenRouter key is needed.
- **Light, Apple-inspired UI** — a landing page with a **How it works** flow dialog, plus separate Home, Sources, Ask and Settings pages.
- **Inspectable answers** — open any workflow step to review retrieved passages, grading decisions, rewritten queries, web results and sources.
- **Works as a Streamlit app** — one entry file, `corrective_rag.py`, with a standalone `index.html` landing page for GitHub Pages.

## Pages

| Page | What it does |
| --- | --- |
| **Home** | Landing hero, provider strip, feature cards, five-step loop summary, and the **How it works** flow dialog. |
| **Sources** | Index a URL or upload a PDF, TXT or Markdown file. Shows stats, source list, embedding signature, re-index banner and delete actions. |
| **Ask** | Ask a question or pick a starter prompt. Streams the answer, shows a mode badge, source chips, workflow trace expanders and session history. |
| **Settings** | Answer model, embeddings, web search and storage tabs. API keys, provider switches, model loading, connection tests and web search test. |

## Corrective workflow

```text
User question
     │
     ▼
Vector retrieval over indexed sources (SQLite / PostgreSQL)
     │
     ▼
Relevance grading of each passage (answer model, JSON yes/no)
     │
     ├── Relevant evidence ─────────────────► Write answer with citations
     │
     └── Weak evidence
             │
             ▼
       Query rewrite (search-optimized question)
             │
             ▼
       Web search (OpenRouter / Tavily / DuckDuckGo)
             │
             ▼
       Write answer with citations
       (fallback: best local passages, or general knowledge — labelled)
```

## Providers

### Answer model

| Provider | Default model | Key |
| --- | --- | --- |
| OpenRouter | `nvidia/nemotron-3.5-super-vl:free` | `OPENROUTER_API_KEY` |
| OpenAI | `gpt-6.2-sol` | `OPENAI_API_KEY` |
| Anthropic (Claude) | `claude-sonnet-5-6` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini-3.8-flash` | `GEMINI_API_KEY` |
| Groq | `openai/gpt-oss-120b` | `GROQ_API_KEY` |
| Mistral AI | `mistral-large-latest` | `MISTRAL_API_KEY` |
| DeepSeek | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| xAI (Grok) | `grok-4.7` | `XAI_API_KEY` |
| Together AI | `deepseek-ai/DeepSeek-V4.1-Flash` | `TOGETHER_API_KEY` |
| Ollama (local / cloud) | `llama3.2` | not required |
| Custom OpenAI-compatible | any | optional |

Model names in the app are presets with a free-text option: pick a listed model or type any model ID, or click **Load models** to fetch the live list from the provider.

### Embeddings

| Provider | Default model | Key |
| --- | --- | --- |
| Built-in offline | `hash-768` | not required |
| OpenAI | `text-embedding-3-small` | `OPENAI_API_KEY` |
| Google Gemini | `gemini-embedding-001` | `GEMINI_API_KEY` |
| OpenRouter | `openai/text-embedding-3-small` | `OPENROUTER_API_KEY` |
| Mistral AI | `mistral-embed` | `MISTRAL_API_KEY` |
| Ollama | `nomic-embed-text` | not required |
| Custom OpenAI-compatible | any | optional |

Changing the embedding provider or model changes the vector space. Existing sources are shown as **Needs re-index** on the Sources page; click **Re-index sources** to embed them again.

### Web search (recovery step)

| Provider | Key | Notes |
| --- | --- | --- |
| OpenRouter Web Search | `OPENROUTER_API_KEY` | Default. Uses the OpenRouter web plugin and returns URL citations. |
| Tavily | `TAVILY_API_KEY` (optional) | Leave the key empty to use Tavily's keyless mode (free, rate-limited). |
| DuckDuckGo | none | Best effort. Parses DuckDuckGo's HTML results; can be rate-limited. |
| Off | none | No web search. Weak evidence falls back to the best local passages or general knowledge. |

## Getting started

Prerequisites: Python 3.11 or newer (3.12 recommended).

```bash
git clone https://github.com/sudeep-06/Verity-Corrective_RAG.git
cd Verity-Corrective_RAG

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # optional: add keys here
```

Run the app:

```bash
streamlit run corrective_rag.py
```

Open `http://localhost:8501`. The default setup needs only an OpenRouter key:

1. Open **Settings → API keys** and paste your OpenRouter key.
2. Keep **OpenRouter** for the answer model, **Built-in (offline, no API)** for embeddings and **OpenRouter Web Search** for search. Or pick any other provider combination.
3. Optional: add a document URL on **Sources** and click **Index URL**.
4. Open **Ask** and ask a question.

API keys can also come from `.env`, environment variables or `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`). Keys entered in the UI stay in the browser session only. Never commit keys.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | Answer model, embeddings and web search on OpenRouter |
| `OPENAI_API_KEY` | — | OpenAI answer model or embeddings |
| `ANTHROPIC_API_KEY` | — | Anthropic Claude answer model |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | Google Gemini answer model or embeddings |
| `GROQ_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `XAI_API_KEY`, `TOGETHER_API_KEY` | — | Other answer providers |
| `CUSTOM_API_KEY` | — | Custom OpenAI-compatible provider (optional) |
| `OLLAMA_API_KEY` | — | Ollama Cloud key (optional; local Ollama needs none) |
| `TAVILY_API_KEY` | — | Tavily web search (optional; keyless mode works without it) |
| `DATABASE_URL` | `sqlite:///data/verity.sqlite` | SQLite file or PostgreSQL URL for sources and embeddings |
| `VERITY_WORKSPACE` | `default` | Workspace name that groups sources |
| `DEFAULT_DOC_URL` | arXiv 2307.09288 PDF | URL pre-filled on the Sources page |

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub**.
3. Choose repository `sudeep-06/Verity-Corrective_RAG`, branch `main`.
4. Set **Main file path** to `corrective_rag.py`.
5. Optional: in **Advanced settings**, select Python **3.12** (3.11+ works). `requirements.txt` installs all dependencies.
6. Click **Deploy**. Before or after deploy, open **App settings → Secrets** and add the keys for the providers you use, for example:

   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   # Optional persistence across restarts / redeploys:
   DATABASE_URL = "postgresql://user:password@host/dbname?sslmode=require"
   VERITY_WORKSPACE = "default"
   ```

7. Open the app URL. In **Settings**, keep OpenRouter (or pick your provider), then index sources and ask questions.

Notes for Streamlit Cloud:

- The local SQLite file (`data/verity.sqlite`) lives on the app container and is lost when the app restarts or redeploys. Use a PostgreSQL `DATABASE_URL` (for example Neon or Supabase) to keep your sources.
- The built-in offline embedder needs no API key. For stronger retrieval, use a hosted embedding model and re-index sources if you change it.
- The workspace name `VERITY_WORKSPACE` groups sources. Use the same name on every deployment that shares a database.

## Standalone landing page

`index.html` is a light, Apple-inspired landing page with the **How it works** flow dialog and a **Launch app** button pointing to the existing deployment (`https://corrective-rag-agent.streamlit.app`). It has no build step. Enable GitHub Pages from the `main` branch (repository root) to publish it. Update the link inside `index.html` if your Streamlit app URL is different.

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests -q
```

The test suite covers provider settings, ingestion, chunking, offline embeddings, SQL storage, re-indexing, vector retrieval, the corrective pipeline (local, web, weak-local and general paths), web search parsers, chat/embedding adapters and Streamlit UI smoke tests with `AppTest`.

## Project structure

```text
corrective_rag.py          Streamlit entry file (page router)
index.html                 Standalone landing page (GitHub Pages)
app/
  settings.py              Provider presets, Settings, missing settings checks
  providers.py             Chat, embeddings, web search, model listing
  ingest.py                URL, PDF, TXT and Markdown loading + chunking
  store.py                 SQLAlchemy storage (sources, chunks, embeddings)
  retrieval.py             Cosine vector retrieval
  pipeline.py              Corrective RAG workflow (retrieve, grade, recover, answer)
  embeddings.py            Offline hashing embedder
  text.py                  Tokenizer helpers
  ui/
    theme.py               Light Apple-style theme and HTML blocks
    common.py              Session state, navigation, settings builder
    landing.py             Home page and How it works dialog
    sources_page.py        Sources page
    ask_page.py            Ask page with trace and history
    settings_page.py       Providers, keys, search and storage settings
tests/
  test_core.py             Core unit tests
  test_app.py              Streamlit AppTest smoke tests
.streamlit/
  config.toml              Light theme and upload setting
  secrets.toml.example     Secrets template for local use and Cloud
```

## Limitations

Web search can introduce evidence with different freshness and trust from your local corpus. Always check source attribution and validate external claims. Relevance grading and query rewriting depend on the chosen model. The built-in offline embedder is a lightweight hashing embedder; use a hosted embedding model for stronger semantic retrieval. DuckDuckGo and Tavily keyless mode can be rate-limited.

## License

See [LICENSE](LICENSE).
