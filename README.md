<div align="center">

# 🔄 Corrective RAG Agent

### A retrieval workflow that checks evidence, rewrites queries and falls back to web search

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![OpenRouter](https://img.shields.io/badge/API-OpenRouter-6467F2)](https://openrouter.ai/)
[![Qdrant](https://img.shields.io/badge/Vector%20Store-Qdrant-DC244C)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

## Overview

Corrective RAG Agent is a Streamlit-based RAG application that adds feedback and recovery steps to a conventional retrieve-and-generate pipeline. It retrieves candidate passages from Qdrant, grades their relevance, and can transform the query or use web search when the local evidence is insufficient.

The implementation uses **OpenRouter** as the single API gateway for chat completions, embeddings and web search, **LangGraph** for workflow orchestration, **Qdrant** as the vector store, and **Streamlit** for the interface.

## Features

- Retrieve document chunks from Qdrant.
- Grade retrieved documents for relevance.
- Transform or rewrite queries when evidence is weak.
- Fall back to OpenRouter's built-in web search plugin when local documents are insufficient.
- Generate embeddings through OpenRouter's `/api/v1/embeddings` endpoint.
- Use a single OpenRouter API key for embeddings, grading, generation and web search.
- Interact through a Streamlit interface with step-by-step inspection.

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
| User interface | Streamlit |

## Prerequisites

- Python 3.11+.
- An [OpenRouter API key](https://openrouter.ai/keys) for chat, embeddings and web search.
- A Qdrant instance (local via Docker or cloud).

## Getting started

Clone the repository:

```bash
git clone https://github.com/sudeep-06/corrective-rag-agent.git
cd corrective-rag-agent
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

Run the application:

```bash
streamlit run corrective_rag.py
```

## Evaluation recommendations

Test with questions that are answerable from the local corpus, questions with partially relevant evidence, and questions absent from the corpus. Measure retrieval recall, relevance-grader agreement, answer faithfulness and the quality of web fallback separately. The default free model is useful for zero-cost testing; switch `OPENROUTER_MODEL` to a stronger paid model for higher-quality grading and generation.

## Limitations

Web search can introduce evidence with different freshness and trust characteristics from the local corpus. Preserve source attribution and validate external claims. Relevance grading and query rewriting are model-dependent and should be evaluated against representative test cases.

## License

See [LICENSE](LICENSE).
