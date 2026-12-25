<div align="center">

# Verity

### Corrective RAG agent — answers that check their own work

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![OpenRouter](https://img.shields.io/badge/API-OpenRouter-6467F2)](https://openrouter.ai/)
[![Qdrant](https://img.shields.io/badge/Vector%20Store-Qdrant-DC244C)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

## Overview

**Verity** is a corrective RAG (Retrieval-Augmented Generation) agent built with Streamlit. It adds feedback and recovery steps to a conventional retrieve-and-generate pipeline: it retrieves candidate passages from Qdrant, grades their relevance, rewrites weak queries, and falls back to live web search when the local evidence is insufficient.

The implementation uses **OpenRouter** as the single API gateway for chat completions, embeddings and web search, **LangGraph** for workflow orchestration, **Qdrant** as the vector store, and **Streamlit** for the interface.

## Features

- **Self-correcting retrieval** — grade every retrieved passage and recover when evidence is weak.
- **Query rewriting** — transform under-specified questions into search-optimized queries.
- **Web search fallback** — use OpenRouter's built-in web search plugin when local documents are not enough.
- **One API key** — embeddings, grading, query rewriting, generation and web search all run through OpenRouter.
- **Bring your own document** — index a web URL or upload a PDF, TXT or Markdown file from the interface.
- **Inspectable pipeline** — expand each workflow step to review retrieved passages, grading decisions, rewritten queries, web results and the final answer with its sources.
- **Focused dark interface** — a custom, restrained dark theme with a collapsible sidebar for configuration.

## Interface

Verity ships with a custom dark Streamlit theme defined in `.streamlit/config.toml` and `corrective_rag.py` (no separate frontend build step).

- **Sidebar** — enter your OpenRouter API key and chat model; the embedding model and Qdrant endpoint are shown at a glance.
- **Knowledge base** — choose a document URL or upload a file. Chunks are embedded through OpenRouter and stored in Qdrant; the card reports the chunk count, vector width and collection name once indexed.
- **Question** — ask a question or pick one of the starter prompts.
- **Workflow trace** — follow the path taken by the agent (`Retrieval → Relevance grading → Query rewrite → Web search → Answer synthesis`) and expand any step to inspect its evidence.
- **How it works** — a button beside the hero opens a flow dialog showing the five-step corrective loop and the branch between sufficient and weak evidence.
- **Answer** — read the grounded response with clickable source chips.

## Landing page

`index.html` is a standalone dark landing page for Verity with a **How it works** flow dialog and a **Launch app** button. It has no build step; enable GitHub Pages from the `main` branch (repository root) to publish it. If your Streamlit deployment uses a different address, update the `https://corrective-rag-agent.streamlit.app` links in `index.html`.

## Corrective workflow

```text
User question
     │
     ▼
Qdrant document retrieval
     │
     ▼
Document relevance grading
     │
     ├── Relevant evidence ──► Generate answer
     │
     └── Weak evidence
             │
             ▼
       Query transformation
             │
             ▼
       Retry retrieval / web search
             │
             ▼
       Generate evidence-aware answer
```

## Technology

| Component | Technology |
|---|---|
| Workflow orchestration | LangGraph |
| Vector database | Qdrant |
| Embeddings | OpenRouter (`openai/text-embedding-3-small` by default) |
| Relevance grading and generation | OpenRouter chat models |
| Web search fallback | OpenRouter web plugin |
| User interface | Streamlit (custom dark theme) |

## Prerequisites

- Python 3.11+.
- An [OpenRouter API key](https://openrouter.ai/keys) for chat, embeddings and web search.
- A Qdrant instance (local via Docker or cloud).

## Getting started

Clone the repository:

```bash
git clone https://github.com/sudeep-06/Verity-Corrective_RAG.git
cd Verity-Corrective_RAG
```

Start a local Qdrant instance:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure OpenRouter:

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY (and optionally the model slugs)
```

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | Required. Used for chat, embeddings and web search |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Chat model used for grading, query rewriting and generation |
| `OPENROUTER_EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API base URL |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_API_KEY` | unset | Optional Qdrant API key (for example, Qdrant Cloud) |
| `DEFAULT_DOC_URL` | arXiv 2307.09288 PDF | Document URL pre-filled in the UI |

The OpenRouter API key and chat model can also be entered directly in the app sidebar. Never commit credentials.

Run Verity:

```bash
streamlit run corrective_rag.py
```

## Evaluation recommendations

Test with questions that are answerable from the local corpus, questions with partially relevant evidence, and questions absent from the corpus. Measure retrieval recall, relevance-grader agreement, answer faithfulness and the quality of web fallback separately. The default free model is useful for zero-cost testing; switch `OPENROUTER_MODEL` to a stronger paid model for higher-quality grading and generation.

## Limitations

Web search can introduce evidence with different freshness and trust characteristics from the local corpus. Preserve source attribution and validate external claims. Relevance grading and query rewriting are model-dependent and should be evaluated against representative test cases.

## License

See [LICENSE](LICENSE).
