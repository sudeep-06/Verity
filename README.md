<div align="center">

# 🔄 Corrective RAG Agent

### A retrieval workflow that checks evidence, rewrites queries and falls back to web search

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![Qdrant](https://img.shields.io/badge/Vector%20Store-Qdrant-DC244C)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

## Overview

Corrective RAG Agent is a Streamlit-based RAG application that adds feedback and recovery steps to a conventional retrieve-and-generate pipeline. It retrieves candidate passages from Qdrant, grades their relevance, and can transform the query or use web search when the local evidence is insufficient.

The implementation combines OpenAI embeddings, Claude for relevance assessment and answer generation, LangGraph for workflow orchestration, and Tavily for web search fallback.

## Features

- Retrieve document chunks from Qdrant.
- Grade retrieved documents for relevance.
- Transform or rewrite queries when evidence is weak.
- Fall back to Tavily web search when local documents are insufficient.
- Use separate model capabilities for embeddings and reasoning.
- Interact through a Streamlit interface.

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
| Embeddings | OpenAI |
| Relevance grading and generation | Anthropic Claude |
| Web search fallback | Tavily |
| User interface | Streamlit |

## Prerequisites

- Python environment compatible with `requirements.txt`.
- OpenAI API key for embeddings.
- Anthropic API key for Claude.
- Tavily API key for web search.
- Qdrant instance (local or cloud).

## Getting started

```bash
git clone https://github.com/sudeep-06/corrective-rag-agent.git
cd corrective-rag-agent
pip install -r requirements.txt
```

Configure the required API keys and Qdrant connection using environment variables or local configuration. Never commit credentials.

Run the application:

```bash
streamlit run corrective_rag.py
```

## Evaluation recommendations

Test with questions that are answerable from the local corpus, questions with partially relevant evidence, and questions absent from the corpus. Measure retrieval recall, relevance-grader agreement, answer faithfulness and the quality of web fallback separately.

## Limitations

Web search can introduce evidence with different freshness and trust characteristics from the local corpus. Preserve source attribution and validate external claims. Relevance grading and query rewriting are model-dependent and should be evaluated against representative test cases.

## License

See [LICENSE](LICENSE).
