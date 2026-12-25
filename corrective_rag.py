from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
from typing import Any, Dict, TypedDict

import requests
import streamlit as st
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
DEFAULT_EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
DEFAULT_DOC_URL = os.getenv("DEFAULT_DOC_URL", "https://arxiv.org/pdf/2307.09288.pdf")
APP_NAME = "Verity"
APP_TITLE = "Verity · Corrective RAG Agent"
APP_URL = "https://github.com/sudeep-06/Verity-Corrective_RAG"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBEDDING_BATCH_SIZE = 64
RETRIEVAL_TOP_K = 4
WEB_SEARCH_MAX_RESULTS = 3


# ---------------------------------------------------------------------------
# OpenRouter helpers (chat, embeddings, web search — all through one API key)
# ---------------------------------------------------------------------------


def _openrouter_headers(api_key: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": APP_URL,
        "X-Title": APP_TITLE,
    }


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _post_json(url: str, api_key: str, payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    """POST JSON to OpenRouter with retries on transient/rate-limit errors."""
    response = requests.post(url, headers=_openrouter_headers(api_key), json=payload, timeout=timeout)

    if response.status_code == 429 or response.status_code >= 500:
        # Retryable
        raise requests.HTTPError(
            f"OpenRouter request failed ({response.status_code}): {response.text[:500]}",
            response=response,
        )
    if not response.ok:
        raise RuntimeError(f"OpenRouter request failed ({response.status_code}): {response.text[:500]}")
    return response.json()


class OpenRouterEmbeddings(Embeddings):
    """LangChain Embeddings backed by OpenRouter's /api/v1/embeddings endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = OPENROUTER_BASE_URL,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        timeout: int = 120,
    ) -> None:
        if not api_key:
            raise ValueError("An OpenRouter API key is required for embeddings.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [text if text.strip() else " " for text in texts[start : start + self.batch_size]]
            data = _post_json(
                f"{self.base_url}/embeddings",
                self.api_key,
                {"model": self.model, "input": batch},
                timeout=self.timeout,
            )
            items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
            if len(items) != len(batch):
                raise RuntimeError(
                    f"OpenRouter embeddings returned {len(items)} vectors for {len(batch)} inputs."
                )
            vectors.extend(item["embedding"] for item in items)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def openrouter_web_search(
    query: str,
    api_key: str,
    model: str,
    max_results: int = WEB_SEARCH_MAX_RESULTS,
) -> list[Document]:
    """Run a web search through OpenRouter's web plugin and return cited results."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a web research assistant. Use the provided web search results "
                    "to answer the query concisely."
                ),
            },
            {"role": "user", "content": query},
        ],
        "plugins": [{"id": "web", "max_results": max_results}],
        "temperature": 0,
        "max_tokens": 500,
    }
    data = _post_json(f"{OPENROUTER_BASE_URL}/chat/completions", api_key, payload, timeout=180)
    if "error" in data:
        raise RuntimeError(f"OpenRouter web search failed: {data['error']}")

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenRouter web search returned no choices.")
    message = choices[0].get("message") or {}
    annotations = message.get("annotations") or []

    documents: list[Document] = []
    seen_urls: set[str] = set()
    for annotation in annotations:
        citation = annotation.get("url_citation") or {}
        url = (citation.get("url") or "").strip()
        title = (citation.get("title") or url or "Web result").strip()
        content = (citation.get("content") or "").strip()
        if not url and not content:
            continue
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        documents.append(
            Document(
                page_content=f"Title: {title}\nURL: {url}\nContent: {content}".strip(),
                metadata={"source": url or "openrouter_web_search", "title": title, "query": query},
            )
        )
        if len(documents) >= max_results:
            break

    # If the model answered without inline citations, keep its answer as fallback context.
    if not documents and (message.get("content") or "").strip():
        documents.append(
            Document(
                page_content=message["content"].strip(),
                metadata={
                    "source": "openrouter_web_search",
                    "title": "OpenRouter web search answer",
                    "query": query,
                },
            )
        )
    return documents


# ---------------------------------------------------------------------------
# Document loading and Qdrant indexing
# ---------------------------------------------------------------------------


def _extract_pdf_text(source: Any) -> str:
    reader = PdfReader(source)
    pages: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append(text)
    return "\n\n".join(pages)


def load_documents(file_or_url: str, is_url: bool = True) -> list[Document]:
    """Load a document from a URL or local file path."""
    if is_url:
        response = requests.get(
            file_or_url,
            timeout=60,
            headers={"User-Agent": "Mozilla/5.0 (compatible; CorrectiveRAGAgent/1.0)"},
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        clean_url = file_or_url.lower().split("?")[0]
        is_pdf = (
            "pdf" in content_type
            or clean_url.endswith(".pdf")
            or response.content[:4] == b"%PDF"
        )
        if is_pdf:
            text = _extract_pdf_text(io.BytesIO(response.content))
            title = "PDF document"
        else:
            soup = BeautifulSoup(response.text, "html.parser")
            title = soup.title.get_text(strip=True) if soup.title else file_or_url
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
        if not text.strip():
            raise ValueError("No text could be extracted from the URL.")
        return [Document(page_content=text, metadata={"source": file_or_url, "title": title})]

    extension = os.path.splitext(file_or_url)[1].lower()
    if extension == ".pdf":
        text = _extract_pdf_text(file_or_url)
    elif extension in {".txt", ".md"}:
        with open(file_or_url, "r", encoding="utf-8", errors="ignore") as handle:
            text = handle.read()
    else:
        raise ValueError(f"Unsupported file type: {extension}")
    if not text.strip():
        raise ValueError("No text could be extracted from the file.")
    name = os.path.basename(file_or_url)
    return [Document(page_content=text, metadata={"source": file_or_url, "title": name})]


def load_uploaded_document(filename: str, data: bytes) -> list[Document]:
    """Load an uploaded PDF/TXT/MD file held in memory."""
    extension = os.path.splitext(filename)[1].lower()
    if extension == ".pdf":
        text = _extract_pdf_text(io.BytesIO(data))
    elif extension in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {extension}")
    if not text.strip():
        raise ValueError("No text could be extracted from the file.")
    return [Document(page_content=text, metadata={"source": filename, "title": filename})]


def collection_name_for(source_key: str) -> str:
    digest = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:10]
    return f"rag-qdrant-{digest}"


def build_index(
    api_key: str,
    embedding_model: str,
    qdrant_url: str,
    qdrant_api_key: str | None,
    source_key: str,
    documents: list[Document],
) -> tuple[str, int, int]:
    """Split, embed via OpenRouter, and upsert into Qdrant."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    splits = [split for split in splitter.split_documents(documents) if split.page_content.strip()]
    if not splits:
        raise ValueError("No text chunks were produced from the document.")

    embeddings = OpenRouterEmbeddings(api_key=api_key, model=embedding_model)
    vectors = embeddings.embed_documents([split.page_content for split in splits])
    dimension = len(vectors[0])
    collection_name = collection_name_for(source_key)

    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # collection did not exist
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )
    points = [
        PointStruct(
            id=index,
            vector=vector,
            payload={"page_content": split.page_content, "metadata": dict(split.metadata)},
        )
        for index, (split, vector) in enumerate(zip(splits, vectors))
    ]
    client.upsert(collection_name=collection_name, points=points)
    return collection_name, len(splits), dimension


# ---------------------------------------------------------------------------
# Corrective RAG graph
# ---------------------------------------------------------------------------


class GraphState(TypedDict):
    keys: Dict[str, Any]


def create_chat_model(config: Dict[str, Any], **kwargs: Any) -> ChatOpenRouter:
    return ChatOpenRouter(
        model=config["model"],
        api_key=config["api_key"],
        app_url=APP_URL,
        app_title=APP_TITLE,
        **kwargs,
    )


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("~-retrieve-~")
    keys = state["keys"]
    question = keys["question"]
    config = keys["config"]
    collection_name = config.get("collection_name")

    if not collection_name:
        return {"keys": {**keys, "documents": []}}

    try:
        embeddings = OpenRouterEmbeddings(
            api_key=config["api_key"],
            model=config.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
        )
        query_vector = embeddings.embed_query(question)
        client = QdrantClient(url=config["qdrant_url"], api_key=config.get("qdrant_api_key"))
        result = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=RETRIEVAL_TOP_K,
            with_payload=True,
        )
        documents = []
        for point in result.points:
            payload = point.payload or {}
            documents.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=payload.get("metadata", {}),
                )
            )
        return {"keys": {**keys, "documents": documents}}
    except Exception as error:
        print(f"Retrieval error: {error}")
        st.error(f"Retrieval error: {error}")
        return {"keys": {**keys, "documents": []}}


def generate(state: GraphState) -> Dict[str, Any]:
    """Generate an answer using the configured OpenRouter chat model."""
    print("~-generate-~")
    keys = state["keys"]
    question = keys["question"]
    documents = keys["documents"]
    config = keys["config"]
    try:
        prompt = PromptTemplate(
            template="""Based on the following context, please answer the question.
            Context: {context}
            Question: {question}
            Answer:""",
            input_variables=["context", "question"],
        )
        llm = create_chat_model(config, temperature=0, max_tokens=1000)
        context = "\n\n".join(doc.page_content for doc in documents)
        rag_chain = (
            {"context": lambda _: context, "question": lambda _: question}
            | prompt
            | llm
            | StrOutputParser()
        )
        generation = rag_chain.invoke({})
        return {"keys": {**keys, "generation": generation}}
    except Exception as error:
        error_msg = f"Error in generate function: {error}"
        print(error_msg)
        st.error(error_msg)
        return {
            "keys": {
                **keys,
                "generation": "Sorry, I encountered an error while generating the response.",
            }
        }


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """Determine whether retrieved documents are relevant to the question."""
    print("~-check relevance-~")
    keys = state["keys"]
    question = keys["question"]
    documents = keys["documents"]
    config = keys["config"]

    llm = create_chat_model(config, temperature=0, max_tokens=1000)
    prompt = PromptTemplate(
        template="""You are grading the relevance of a retrieved document to a user question.
        Return ONLY a JSON object with a "score" field that is either "yes" or "no".
        Do not include any other text or explanation.

        Document: {context}
        Question: {question}

        Rules:
        - Check for related keywords or semantic meaning
        - Use lenient grading to only filter clear mismatches
        - Return exactly like this example: {{"score": "yes"}} or {{"score": "no"}}""",
        input_variables=["context", "question"],
    )
    chain = prompt | llm | StrOutputParser()

    filtered_docs: list[Document] = []
    search = "No"
    for document in documents:
        try:
            response = chain.invoke({"question": question, "context": document.page_content})
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                response = json_match.group()
            score = json.loads(response)
            if str(score.get("score", "")).strip().lower() == "yes":
                print("~-grade: document relevant-~")
                filtered_docs.append(document)
            else:
                print("~-grade: document not relevant-~")
                search = "Yes"
        except Exception as error:
            print(f"Error grading document: {error}")
            # On error, keep the document to be safe
            filtered_docs.append(document)
            continue

    return {"keys": {**keys, "documents": filtered_docs, "run_web_search": search}}


def transform_query(state: GraphState) -> Dict[str, Any]:
    """Transform the query into a better search-optimized question."""
    print("~-transform query-~")
    keys = state["keys"]
    question = keys["question"]
    config = keys["config"]

    prompt = PromptTemplate(
        template="""Generate a search-optimized version of this question by
        analyzing its core semantic meaning and intent.
        \n ------- \n
        {question}
        \n ------- \n
        Return only the improved question with no additional text:""",
        input_variables=["question"],
    )
    llm = create_chat_model(config, temperature=0, max_tokens=1000)
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question}).strip()

    return {
        "keys": {**keys, "question": better_question or question},
    }


def web_search(state: GraphState) -> Dict[str, Any]:
    """Web search using OpenRouter's web plugin (replaces Tavily)."""
    print("~-web search-~")
    keys = state["keys"]
    question = keys["question"]
    documents = list(keys["documents"])
    config = keys["config"]

    progress_placeholder = st.empty()
    progress_placeholder.info("Initiating web search through OpenRouter...")
    try:
        web_documents = openrouter_web_search(
            question,
            api_key=config["api_key"],
            model=config["model"],
            max_results=WEB_SEARCH_MAX_RESULTS,
        )
        if not web_documents:
            progress_placeholder.warning("No search results found")
            return {"keys": {**keys, "documents": documents, "question": question}}
        documents.extend(web_documents)
        progress_placeholder.success(
            f"Successfully added {len(web_documents)} search results"
        )
        return {"keys": {**keys, "documents": documents, "question": question}}
    except Exception as error:
        error_msg = f"Web search error: {error}"
        print(error_msg)
        progress_placeholder.error(error_msg)
        return {"keys": {**keys, "documents": documents, "question": question}}
    finally:
        progress_placeholder.empty()


def decide_to_generate(state: GraphState) -> str:
    print("~-decide to generate-~")
    state_dict = state["keys"]
    search = state_dict["run_web_search"]
    if search == "Yes":
        print("~-decision: transform query and run web search-~")
        return "transform_query"
    print("~-decision: generate-~")
    return "generate"


def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        },
    )
    workflow.add_edge("transform_query", "web_search")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


# ---------------------------------------------------------------------------
# Streamlit UI — restrained, Apple-inspired dark interface
# ---------------------------------------------------------------------------

BRAND_ICON = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M5 7.5C5 6.11929 6.11929 5 7.5 5H16.5C17.8807 5 19 6.11929 19 7.5V12'
    'C19 13.3807 17.8807 14.5 16.5 14.5H11L7.5 18V14.5H7.5C6.11929 14.5 5 13.3807 5 12V7.5Z" '
    'stroke="#F5F5F7" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M9 9.5H15" stroke="#F5F5F7" stroke-width="1.8" stroke-linecap="round"/>'
    '</svg>'
)

FOOTER_HTML = (
    '<div class="footer-note">Verity&nbsp;&nbsp;·&nbsp;&nbsp;OpenRouter&nbsp;&nbsp;·&nbsp;&nbsp;'
    'Qdrant&nbsp;&nbsp;·&nbsp;&nbsp;LangGraph</div>'
)

HOW_IT_WORKS_HTML = """
<div class="how-intro">Verity checks its own evidence before it writes an answer.</div>
<div class="flow-list">
  <div class="flow-item">
    <div class="flow-num">01</div>
    <div class="flow-body">
      <div class="flow-title">Retrieve</div>
      <div class="flow-desc">Candidate passages are fetched from Qdrant using OpenRouter embeddings.</div>
    </div>
  </div>
  <div class="flow-item">
    <div class="flow-num">02</div>
    <div class="flow-body">
      <div class="flow-title">Grade relevance</div>
      <div class="flow-desc">Each passage is judged against the question.</div>
    </div>
  </div>
  <div class="flow-branch">
    <span class="flow-pill good">Sufficient → jump to 05</span>
    <span class="flow-pill warn">Weak → recover below</span>
  </div>
  <div class="flow-item optional">
    <div class="flow-num">03</div>
    <div class="flow-body">
      <div class="flow-title">Rewrite query</div>
      <div class="flow-desc">The question is transformed into a search-optimized query.</div>
    </div>
  </div>
  <div class="flow-item optional">
    <div class="flow-num">04</div>
    <div class="flow-body">
      <div class="flow-title">Search the web</div>
      <div class="flow-desc">OpenRouter's web plugin supplies fresh external evidence.</div>
    </div>
  </div>
  <div class="flow-item final">
    <div class="flow-num">05</div>
    <div class="flow-body">
      <div class="flow-title">Answer</div>
      <div class="flow-desc">The final response is synthesized from the evidence with clickable sources.</div>
    </div>
  </div>
</div>
"""

STEP_META = {
    "retrieve": ("Retrieval", "Qdrant similarity search"),
    "grade_documents": ("Relevance grading", "Evidence check"),
    "transform_query": ("Query rewrite", "Search optimization"),
    "web_search": ("Web search", "OpenRouter web search"),
    "generate": ("Answer synthesis", "Grounded response"),
}

THEME_CSS = """
<style>
:root {
    --bg: #000000;
    --surface: #111113;
    --surface-2: #1c1c1e;
    --surface-3: #2c2c2e;
    --border: rgba(255, 255, 255, 0.09);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text: #f5f5f7;
    --text-secondary: #a1a1a6;
    --text-tertiary: #6e6e73;
    --accent: #2997ff;
    --green: #30d158;
    --yellow: #ffd60a;
    --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
        "Helvetica Neue", Helvetica, Arial, sans-serif;
    --font-mono: "SF Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, .stApp, [class*="css"] {
    font-family: var(--font-sans);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

.stApp {
    background:
        radial-gradient(900px 420px at 50% -180px, rgba(41, 151, 255, 0.07), transparent 70%),
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stToolbar"] {
    background: transparent;
}
[data-testid="stStatusWidget"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], [data-testid="stDecoration"], #MainMenu, footer {
    display: none !important;
}

.block-container {
    padding-top: 2.1rem;
    padding-bottom: 3.5rem;
    max-width: 960px;
}

/* ---------------- Sidebar ---------------- */

[data-testid="stSidebar"] {
    background: #0a0a0b;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.9rem;
    padding-bottom: 1.5rem;
}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    height: 34px;
    min-height: 0;
    padding: 0;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 0.15rem;
}
[data-testid="stSidebarCollapseButton"],
[data-testid="stExpandSidebarButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] button {
    width: 32px;
    height: 28px;
    min-height: 0;
    padding: 0;
    border: none !important;
    border-radius: 8px;
    background: transparent !important;
    transition: background 0.15s ease;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stExpandSidebarButton"] button:hover {
    background: rgba(255, 255, 255, 0.07) !important;
}
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
    color: #8e8e93 !important;
}

.brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.7rem;
}
.brand-mark {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 32px;
    background: #1c1c1e;
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.brand-name {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.01em;
    line-height: 1.2;
}
.brand-sub {
    font-size: 0.7rem;
    color: var(--text-tertiary);
    margin-top: 0.1rem;
}
.side-status {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 1.45rem;
    font-size: 0.72rem;
    color: var(--text-secondary);
}
.side-status .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--green);
}
.side-status.warn .dot {
    background: var(--yellow);
}
.side-label {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-tertiary);
    margin: 1.35rem 0 0.5rem;
}
.side-meta {
    display: flex;
    flex-direction: column;
}
.side-meta-row {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
.side-meta-row:first-child {
    border-top: 1px solid rgba(255, 255, 255, 0.06);
}
.side-meta-row span {
    font-size: 0.64rem;
    color: var(--text-tertiary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.side-meta-row code {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-secondary);
    background: transparent;
    padding: 0;
    white-space: normal;
    overflow-wrap: anywhere;
}

/* ---------------- Hero ---------------- */

.hero {
    padding: 0.6rem 0 2rem;
    max-width: 720px;
}
.hero h1 {
    font-family: var(--font-sans) !important;
    font-size: clamp(2.3rem, 4.7vw, 3.35rem) !important;
    line-height: 1.06 !important;
    letter-spacing: -0.03em !important;
    font-weight: 700 !important;
    color: var(--text);
    margin: 0 0 0.85rem !important;
    padding: 0 !important;
}
.hero p {
    font-size: 1.04rem;
    line-height: 1.55;
    color: var(--text-secondary);
    margin: 0;
    max-width: 620px;
}
.hero-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem 0.7rem;
    margin-top: 1rem;
    font-size: 0.72rem;
    color: var(--text-tertiary);
}
.hero-meta span + span::before {
    content: "·";
    margin-right: 0.7rem;
    color: #48484a;
}

/* ---------------- Cards ---------------- */

.st-key-doc_card, .st-key-query_card, .st-key-answer_card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.6rem 1.75rem 1.65rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    margin-bottom: 1rem;
}
.st-key-answer_card {
    border-color: rgba(255, 255, 255, 0.12);
    margin-top: 1.35rem;
}
.st-key-doc_card [data-testid="stTextInput"], .st-key-query_card [data-testid="stTextInput"] {
    margin-bottom: 0;
}

.section-head {
    margin-bottom: 1rem;
}
.section-title {
    font-size: 1.22rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.section-desc {
    font-size: 0.86rem;
    line-height: 1.5;
    color: var(--text-secondary);
    margin: 0;
}
.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text-tertiary);
    margin: 1.35rem 0 0.55rem;
}

/* ---------------- Controls ---------------- */

.stTextInput label, .stFileUploader label {
    color: var(--text-secondary) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    margin-bottom: 0.1rem;
}
.stTextInput input {
    background: var(--surface-2) !important;
    color: var(--text) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 10px !important;
    padding: 0.68rem 0.85rem !important;
    font-size: 0.9rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
    box-shadow: none !important;
}
.stTextInput input::placeholder {
    color: #5a5a5e !important;
}
.stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(41, 151, 255, 0.22) !important;
}

.stRadio > div[role="radiogroup"] {
    display: inline-flex !important;
    gap: 2px;
    padding: 2px;
    background: var(--surface-2);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 10px;
    flex-wrap: nowrap;
}
.stRadio > div[role="radiogroup"] label {
    background: transparent !important;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 0.38rem 0.85rem !important;
    margin: 0 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    cursor: pointer;
    transition: background 0.15s ease, color 0.15s ease;
}
.stRadio > div[role="radiogroup"] label:hover {
    color: var(--text) !important;
}
.stRadio > div[role="radiogroup"] label:has(input:checked) {
    background: #3a3a3c !important;
    color: #ffffff !important;
}
.stRadio [data-testid="stRadioOption"] > div > div:first-child {
    display: none !important;
}
.stRadio [data-testid="stRadioOption"] {
    padding: 0.38rem 0.9rem !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #0d0d0e;
    border: 1px dashed rgba(255, 255, 255, 0.16);
    border-radius: 12px;
    padding: 1rem;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(255, 255, 255, 0.3);
}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--surface-3) !important;
    color: var(--text) !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    font-weight: 500;
}

.stButton button {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 980px;
    font-weight: 500;
    font-size: 0.78rem;
    font-family: var(--font-sans);
    padding: 0.5rem 0.85rem;
    box-shadow: none;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stButton button:hover {
    background: var(--surface-3);
    border-color: rgba(255, 255, 255, 0.16);
    color: #ffffff;
}
.stButton button:focus:not(:active) {
    box-shadow: 0 0 0 3px rgba(41, 151, 255, 0.25);
}

[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    font-size: 0.82rem;
}

[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    background: transparent !important;
    overflow: hidden;
    margin-bottom: 0.5rem !important;
}
[data-testid="stExpander"] summary {
    padding: 0.72rem 1rem !important;
    font-family: var(--font-sans);
    font-size: 0.82rem;
    font-weight: 500;
    color: #d2d2d7;
}
[data-testid="stExpander"] summary:hover {
    background: rgba(255, 255, 255, 0.03);
    color: #ffffff;
}
[data-testid="stExpander"] svg {
    color: var(--text-tertiary);
}

[data-testid="stSpinner"] {
    color: var(--text-secondary);
}

/* ---------------- Index status ---------------- */

.index-status {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-top: 0.9rem;
    font-size: 0.74rem;
    color: var(--text-secondary);
}
.index-status .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--green);
    flex: 0 0 6px;
}
.index-status .sep {
    color: #48484a;
}
.index-status code {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-tertiary);
    background: transparent;
    padding: 0;
}

/* ---------------- Workflow path ---------------- */

.pipeline {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem 0.6rem;
    margin: 1.5rem 0 0.85rem;
}
.pipeline-step {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.76rem;
    color: var(--text);
}
.pipeline-step .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
}
.pipeline-sep {
    color: #48484a;
    font-size: 0.75rem;
}

/* ---------------- How it works dialog ---------------- */

.st-key-hero_actions {
    margin-top: -0.3rem;
    margin-bottom: 1.15rem;
}
.st-key-hero_actions .stButton button {
    background: transparent;
    color: var(--text-secondary);
    border-color: rgba(255, 255, 255, 0.14);
    padding: 0.42rem 0.9rem;
}
.st-key-hero_actions .stButton button:hover {
    color: var(--text);
    background: rgba(255, 255, 255, 0.05);
}
[data-testid="stDialogOverlay"] {
    background: rgba(0, 0, 0, 0.72);
    backdrop-filter: blur(6px);
}
[data-testid="stDialog"] {
    background: #111113;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 22px;
    box-shadow: 0 30px 100px rgba(0, 0, 0, 0.7);
}
[data-testid="stDialog"] h2 {
    font-family: var(--font-sans);
    font-size: 1.32rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
    color: var(--text);
}
.how-intro {
    font-size: 0.9rem;
    line-height: 1.5;
    color: var(--text-secondary);
    margin-bottom: 1.1rem;
}
.flow-list {
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
}
.flow-item {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    padding: 0.82rem 0.95rem;
    border-radius: 12px;
    border: 1px solid var(--border);
    background: #0b0b0c;
}
.flow-item.optional {
    border-style: dashed;
    opacity: 0.9;
}
.flow-item.final {
    border-color: rgba(41, 151, 255, 0.32);
    background: rgba(41, 151, 255, 0.05);
}
.flow-num {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: #6cb6ff;
    padding-top: 0.13rem;
    flex: 0 0 1.5rem;
}
.flow-item.optional .flow-num {
    color: var(--text-tertiary);
}
.flow-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.15rem;
}
.flow-desc {
    font-size: 0.78rem;
    line-height: 1.5;
    color: var(--text-secondary);
}
.flow-branch {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    padding: 0.1rem 0 0.1rem 0.95rem;
}
.flow-pill {
    font-size: 0.68rem;
    font-weight: 500;
    padding: 0.26rem 0.58rem;
    border-radius: 999px;
}
.flow-pill.good {
    color: #7ee787;
    background: rgba(48, 209, 88, 0.10);
    border: 1px solid rgba(48, 209, 88, 0.22);
}
.flow-pill.warn {
    color: #ffd60a;
    background: rgba(255, 214, 10, 0.09);
    border: 1px solid rgba(255, 214, 10, 0.22);
}

/* ---------------- Trace content ---------------- */

.trace-summary {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.75rem;
}
.trace-pill {
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.28rem 0.55rem;
    border-radius: 6px;
    border: 1px solid transparent;
    background: rgba(255, 255, 255, 0.06);
    color: var(--text-secondary);
}
.trace-pill.good {
    color: #7ee787;
    background: rgba(48, 209, 88, 0.11);
}
.trace-pill.warn {
    color: #ffd60a;
    background: rgba(255, 214, 10, 0.10);
}
.trace-pill.accent {
    color: #6cb6ff;
    background: rgba(41, 151, 255, 0.12);
}
.doc-item {
    padding: 0.78rem 0.9rem;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.06);
    background: #0b0b0c;
    margin-bottom: 0.5rem;
}
.doc-item-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.16rem;
    overflow-wrap: anywhere;
}
.doc-item-source {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    color: var(--text-tertiary);
    margin-bottom: 0.42rem;
    overflow-wrap: anywhere;
}
.doc-item-source a {
    color: #6cb6ff;
    text-decoration: none;
}
.doc-item-source a:hover {
    text-decoration: underline;
}
.doc-item-snippet {
    font-size: 0.78rem;
    color: var(--text-secondary);
    line-height: 1.55;
}
.query-box {
    padding: 0.8rem 0.9rem;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.06);
    background: #0b0b0c;
    font-size: 0.82rem;
    color: #d2d2d7;
    line-height: 1.55;
}
.query-box .label {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--text-tertiary);
    display: block;
    margin-bottom: 0.25rem;
}
.query-arrow {
    text-align: center;
    color: var(--text-tertiary);
    padding: 0.3rem 0;
    font-size: 0.8rem;
}

/* ---------------- Answer ---------------- */

.answer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.7rem;
}
.answer-label {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--text-tertiary);
}
.answer-label .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
}
.st-key-answer_body [data-testid="stMarkdownContainer"] p {
    font-size: 1.02rem;
    line-height: 1.65;
    color: var(--text);
}
.st-key-answer_body [data-testid="stMarkdownContainer"] li {
    color: var(--text);
    line-height: 1.65;
    font-size: 0.95rem;
}
.answer-sources {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
    margin-top: 1.05rem;
    padding-top: 0.85rem;
    border-top: 1px solid var(--border);
}
.answer-sources .src-label {
    font-size: 0.7rem;
    font-weight: 500;
    color: var(--text-tertiary);
    margin-right: 0.2rem;
}
.source-chip {
    display: inline-block;
    font-size: 0.68rem;
    color: var(--text-secondary);
    padding: 0.28rem 0.55rem;
    border-radius: 6px;
    border: 1px solid transparent;
    background: var(--surface-2);
    max-width: 280px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-decoration: none !important;
}
a.source-chip:hover {
    color: var(--text);
    border-color: var(--border-strong);
}

.notice-card {
    padding: 1.4rem 1.6rem;
    border-radius: 20px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.55;
}
.notice-card strong {
    color: var(--text);
}

.footer-note {
    margin-top: 2.4rem;
    text-align: center;
    color: #48484a;
    font-size: 0.68rem;
}

@media (max-width: 780px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1.4rem;
    }
    .st-key-doc_card, .st-key-query_card, .st-key-answer_card {
        padding: 1.2rem;
    }
}
</style>
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _render_html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _shorten(text: str, limit: int = 280) -> str:
    cleaned = " ".join(str(text).split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def _set_example_question(prompt: str) -> None:
    st.session_state.user_question = prompt


def _clean_snippet(doc: Document) -> str:
    """Strip web-search scaffolding and markup so trace snippets stay readable."""
    text = str(doc.page_content or "")
    if text.startswith("Title:") and "\nContent:" in text:
        text = text.split("\nContent:", 1)[1]
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def _doc_card(doc: Document, limit: int = 280) -> str:
    title = _esc(doc.metadata.get("title") or "Untitled passage")
    source = str(doc.metadata.get("source") or "")
    snippet = _esc(_shorten(_clean_snippet(doc), limit))
    if source.startswith(("http://", "https://")):
        shown = _shorten(source, 64)
        source_html = f'<a href="{_esc(source)}" target="_blank" rel="noopener noreferrer">{_esc(shown)}</a>'
    else:
        source_html = _esc(source or "local document")
    return (
        '<div class="doc-item">'
        f'<div class="doc-item-title">{title}</div>'
        f'<div class="doc-item-source">{source_html}</div>'
        f'<div class="doc-item-snippet">{snippet}</div>'
        '</div>'
    )


def _source_chip_html(title: str, source: str) -> str:
    label = _esc(_shorten(title or source, 46))
    if source.startswith(("http://", "https://")):
        return (
            f'<a class="source-chip" href="{_esc(source)}" target="_blank" rel="noopener noreferrer" '
            f'title="{_esc(source)}">{label}</a>'
        )
    return f'<span class="source-chip" title="{_esc(source)}">{label}</span>'


def collect_sources(final_state: Dict[str, Any], limit: int = 6) -> list[tuple[str, str]]:
    sources: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for doc in final_state.get("documents", []):
        title = str(doc.metadata.get("title") or doc.metadata.get("source") or "Source")
        source = str(doc.metadata.get("source") or "")
        key = (title, source)
        if key in seen:
            continue
        seen.add(key)
        sources.append((title, source))
        if len(sources) >= limit:
            break
    return sources


def initialize_session_state() -> None:
    """Initialize session state variables for OpenRouter config and indexing."""
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
        st.session_state.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")
        st.session_state.openrouter_model = DEFAULT_MODEL
        st.session_state.openrouter_embedding_model = DEFAULT_EMBEDDING_MODEL
        st.session_state.doc_url = DEFAULT_DOC_URL
        st.session_state.collections = {}
        st.session_state.chunk_counts = {}
        st.session_state.dimensions = {}
        st.session_state.user_question = ""


def render_sidebar() -> None:
    """Sidebar with OpenRouter configuration and runtime metadata."""
    with st.sidebar:
        _render_html(
            '<div class="brand">'
            f'<div class="brand-mark">{BRAND_ICON}</div>'
            '<div><div class="brand-name">Verity</div>'
            '<div class="brand-sub">Corrective RAG agent</div></div>'
            '</div>'
        )

        has_credentials = bool(
            str(st.session_state.get("openrouter_api_key", "")).strip()
            and str(st.session_state.get("openrouter_model", "")).strip()
        )
        status_class = "side-status" if has_credentials else "side-status warn"
        status_text = "OpenRouter · Qdrant ready" if has_credentials else "OpenRouter key required"
        _render_html(f'<div class="{status_class}"><span class="dot"></span>{status_text}</div>')

        _render_html('<div class="side-label">Configuration</div>')
        st.text_input(
            "OpenRouter API Key",
            type="password",
            key="openrouter_api_key",
            help="Required for chat, embeddings and web search. Get one at https://openrouter.ai/keys",
        )
        st.text_input(
            "Chat Model",
            key="openrouter_model",
            help="Any OpenRouter model slug, e.g. anthropic/claude-sonnet-4.6 or a :free model.",
        )

        embedding_model = _esc(st.session_state.get("openrouter_embedding_model", DEFAULT_EMBEDDING_MODEL))
        qdrant_label = _esc(QDRANT_URL.replace("http://", "").replace("https://", ""))
        _render_html(
            '<div class="side-label">Runtime</div>'
            '<div class="side-meta">'
            f'<div class="side-meta-row"><span>Embeddings</span><code>{embedding_model}</code></div>'
            f'<div class="side-meta-row"><span>Vector store</span><code>{qdrant_label}</code></div>'
            '</div>'
        )


def render_hero() -> None:
    _render_html(
        '<section class="hero">'
        '<h1>Answers that check themselves.</h1>'
        '<p>Verity retrieves from your documents, grades every passage for relevance, '
        'rewrites weak queries, and fills the gaps with live web search.</p>'
        '<div class="hero-meta"><span>OpenRouter</span><span>Qdrant</span><span>LangGraph</span></div>'
        '</section>'
    )


@st.dialog("How Verity works", width="large")
def show_how_it_works() -> None:
    """Modal explaining the corrective RAG loop."""
    _render_html(HOW_IT_WORKS_HTML)


def section_header(title: str, description: str) -> None:
    _render_html(
        '<div class="section-head">'
        f'<div class="section-title">{_esc(title)}</div>'
        f'<p class="section-desc">{_esc(description)}</p>'
        '</div>'
    )


def render_path(steps_done: list[str]) -> None:
    if not steps_done:
        return
    labels = []
    for node in steps_done:
        title = STEP_META.get(node, (node.replace("_", " ").title(), ""))[0]
        labels.append(f'<span class="pipeline-step"><span class="dot"></span>{_esc(title)}</span>')
    _render_html('<div class="pipeline">' + '<span class="pipeline-sep">→</span>'.join(labels) + '</div>')


def render_step_details(
    node: str,
    keys: Dict[str, Any],
    previous_keys: Dict[str, Any] | None,
    model: str,
) -> str:
    if node == "retrieve":
        docs = keys.get("documents", [])
        pills = (
            f'<span class="trace-pill accent">{len(docs)} passages retrieved</span>'
            f'<span class="trace-pill">top {RETRIEVAL_TOP_K} nearest vectors</span>'
        )
        cards = "".join(_doc_card(doc, 320) for doc in docs)
        if not cards:
            cards = '<div class="doc-item-snippet">No passages were retrieved. Check that the collection is indexed.</div>'
        return f'<div class="trace-summary">{pills}</div>{cards}'

    if node == "grade_documents":
        docs = keys.get("documents", [])
        kept = len(docs)
        previous_docs = (previous_keys or {}).get("documents", [])
        total = len(previous_docs) if previous_docs else kept
        filtered = max(total - kept, 0)
        search = keys.get("run_web_search") == "Yes"
        pills = (
            f'<span class="trace-pill good">{kept} relevant</span>'
            f'<span class="trace-pill">{filtered} filtered</span>'
        )
        if search:
            pills += '<span class="trace-pill warn">weak evidence · rewriting query and searching the web</span>'
        else:
            pills += '<span class="trace-pill good">evidence sufficient</span>'
        cards = "".join(_doc_card(doc, 260) for doc in docs)
        if not cards:
            cards = '<div class="doc-item-snippet">No local passages passed the relevance check.</div>'
        return f'<div class="trace-summary">{pills}</div>{cards}'

    if node == "transform_query":
        old_question = (previous_keys or {}).get("question", "")
        new_question = keys.get("question", "")
        return (
            '<div class="query-box"><span class="label">Original question</span>'
            f'{_esc(old_question)}</div>'
            '<div class="query-arrow">↓</div>'
            '<div class="query-box"><span class="label">Search-optimized question</span>'
            f'{_esc(new_question)}</div>'
        )

    if node == "web_search":
        docs = keys.get("documents", [])
        web_docs = [doc for doc in docs if doc.metadata.get("query")]
        pills = (
            f'<span class="trace-pill accent">{len(web_docs)} web results</span>'
            '<span class="trace-pill">OpenRouter web search</span>'
        )
        cards = "".join(_doc_card(doc, 320) for doc in web_docs)
        if not cards:
            cards = '<div class="doc-item-snippet">No web results were returned.</div>'
        return f'<div class="trace-summary">{pills}</div>{cards}'

    if node == "generate":
        docs = keys.get("documents", [])
        return (
            '<div class="trace-summary">'
            f'<span class="trace-pill accent">{len(docs)} context passages</span>'
            f'<span class="trace-pill">model · {_esc(model)}</span>'
            '</div>'
        )

    return f'<div class="doc-item-snippet">{_esc(_shorten(str(keys), 400))}</div>'


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_session_state()
    _render_html(THEME_CSS)
    render_sidebar()
    render_hero()
    with st.container(key="hero_actions"):
        if st.button("How it works", key="how_it_works_trigger"):
            show_how_it_works()

    api_key = str(st.session_state.get("openrouter_api_key", "")).strip()
    model = str(st.session_state.get("openrouter_model", "")).strip()
    embedding_model = st.session_state.get("openrouter_embedding_model", DEFAULT_EMBEDDING_MODEL)

    if not api_key or not model:
        _render_html(
            '<div class="notice-card"><strong>Connect OpenRouter to begin.</strong><br>'
            'Add your API key and chat model in the sidebar, then add a document to start asking questions.'
            '</div>'
        )
        _render_html(FOOTER_HTML)
        return

    config: Dict[str, Any] = {
        "api_key": api_key,
        "model": model,
        "embedding_model": embedding_model,
        "qdrant_url": QDRANT_URL,
        "qdrant_api_key": QDRANT_API_KEY,
        "collection_name": None,
    }

    current_source_key: str | None = None
    chunk_count: int | None = None
    dimension: int | None = None

    with st.container(key="doc_card"):
        section_header(
            "Add a document",
            "Paste a URL or upload a PDF, TXT, or Markdown file. Chunks are embedded through OpenRouter "
            "and stored in Qdrant.",
        )
        input_option = st.radio(
            "Source type",
            ["URL", "File Upload"],
            key="input_option",
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_option == "URL":
            url = st.text_input(
                "Document URL",
                key="doc_url",
                placeholder="https://arxiv.org/pdf/2307.09288.pdf",
            ).strip()
            if url:
                current_source_key = f"url:{url}"
        else:
            uploaded_file = st.file_uploader("Upload a document", type=["pdf", "txt", "md"])
            if uploaded_file:
                data = uploaded_file.getvalue()
                current_source_key = "file:" + hashlib.sha256(data).hexdigest()

        if current_source_key and current_source_key not in st.session_state.collections:
            try:
                with st.spinner("Indexing document..."):
                    if input_option == "URL":
                        docs = load_documents(url, is_url=True)
                    else:
                        docs = load_uploaded_document(uploaded_file.name, data)
                    collection, chunk_count, dimension = build_index(
                        api_key=config["api_key"],
                        embedding_model=config["embedding_model"],
                        qdrant_url=config["qdrant_url"],
                        qdrant_api_key=config["qdrant_api_key"],
                        source_key=current_source_key,
                        documents=docs,
                    )
                st.session_state.collections[current_source_key] = collection
                st.session_state.chunk_counts[current_source_key] = chunk_count
                st.session_state.dimensions[current_source_key] = dimension
            except Exception as error:
                st.error(f"Indexing failed: {error}")

        if current_source_key:
            config["collection_name"] = st.session_state.collections.get(current_source_key)
            chunk_count = st.session_state.chunk_counts.get(current_source_key)
            dimension = st.session_state.dimensions.get(current_source_key)
            if config["collection_name"] and chunk_count:
                _render_html(
                    '<div class="index-status"><span class="dot"></span>'
                    f'<span>Ready · {chunk_count} {"chunk" if chunk_count == 1 else "chunks"} · {dimension} dimensions</span>'
                    f'<span class="sep">·</span><code>{_esc(config["collection_name"])}</code>'
                    '</div>'
                )

    with st.container(key="query_card"):
        section_header(
            "Ask a question",
            "The workflow grades every retrieved passage and searches the web only when local evidence falls short.",
        )
        st.text_input(
            "Your question",
            key="user_question",
            placeholder="e.g. What are the key findings and limitations?",
            label_visibility="collapsed",
        )
        example_prompts = ["Summarize the key points", "What are the main findings?", "What are the limitations?"]
        example_columns = st.columns(3)
        for index, (column, prompt) in enumerate(zip(example_columns, example_prompts)):
            with column:
                st.button(
                    prompt,
                    key=f"example_question_{index}",
                    on_click=_set_example_question,
                    args=(prompt,),
                    use_container_width=True,
                )

    user_question = str(st.session_state.get("user_question", "")).strip()
    steps_done: list[str] = []
    trace: list[tuple[str, Dict[str, Any], Dict[str, Any] | None]] = []
    final_state: Dict[str, Any] | None = None

    if user_question and not config["collection_name"]:
        st.warning("Add a document above before asking a question.")
    elif user_question:
        app = build_graph()
        inputs = {"keys": {"question": user_question, "config": config}}
        previous_keys: Dict[str, Any] | None = None
        try:
            with st.spinner("Running retrieval, grading, and synthesis..."):
                for output in app.stream(inputs):
                    for node, value in output.items():
                        current_keys = value["keys"]
                        trace.append((node, current_keys, previous_keys))
                        steps_done.append(node)
                        previous_keys = current_keys
                        final_state = current_keys
        except Exception as error:
            st.error(f"Workflow failed: {error}")

    render_path(steps_done)

    if trace:
        _render_html('<div class="section-label">Workflow</div>')
        for node, current_keys, previous_keys in trace:
            title = STEP_META.get(node, (node.replace("_", " ").title(), ""))[0]
            with st.expander(title):
                _render_html(render_step_details(node, current_keys, previous_keys, model))

    if final_state is not None:
        final_generation = final_state.get("generation") or "No final generation produced."
        with st.container(key="answer_card"):
            _render_html('<div class="answer-head"><div class="answer-label"><span class="dot"></span>Answer</div></div>')
            with st.container(key="answer_body"):
                st.markdown(final_generation)
            sources = collect_sources(final_state)
            if sources:
                chips = "".join(_source_chip_html(title, source) for title, source in sources)
                _render_html(
                    '<div class="answer-sources"><span class="src-label">Sources</span>' + chips + '</div>'
                )

    _render_html(FOOTER_HTML)


if __name__ == "__main__":
    main()
