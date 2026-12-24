from __future__ import annotations

import hashlib
import io
import json
import os
import pprint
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
APP_TITLE = "Corrective RAG Agent"
APP_URL = "https://github.com/sudeep-06/corrective-rag-agent"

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


def format_document(doc: Document) -> str:
    return f"""
    Source: {doc.metadata.get('source', 'Unknown')}
    Title: {doc.metadata.get('title', 'No title')}
    Content: {doc.page_content[:200]}...
    """


def format_state(state: dict) -> str:
    formatted = {}
    for key, value in state.items():
        if key == "config":
            continue  # never display API keys / internal config
        if key == "documents":
            formatted[key] = [format_document(doc) for doc in value]
        else:
            formatted[key] = value
    return formatted


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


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


def setup_sidebar() -> None:
    """Setup sidebar for OpenRouter configuration."""
    with st.sidebar:
        st.subheader("OpenRouter Configuration")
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
        st.caption(f"Embeddings: `{st.session_state.openrouter_embedding_model}` (via OpenRouter)")
        st.caption(f"Vector store: Qdrant at `{QDRANT_URL}`")

        if not st.session_state.openrouter_api_key or not st.session_state.openrouter_model:
            st.warning("Please provide an OpenRouter API key and model")
            st.stop()

        st.session_state.initialized = True


def main() -> None:
    initialize_session_state()
    setup_sidebar()

    config: Dict[str, Any] = {
        "api_key": st.session_state.openrouter_api_key,
        "model": st.session_state.openrouter_model,
        "embedding_model": st.session_state.openrouter_embedding_model,
        "qdrant_url": QDRANT_URL,
        "qdrant_api_key": QDRANT_API_KEY,
        "collection_name": None,
    }

    st.subheader("Document Input")
    input_option = st.radio("Choose input method:", ["URL", "File Upload"])

    source_key: str | None = None
    if input_option == "URL":
        url = st.text_input("Enter document URL:", key="doc_url").strip()
        if url:
            source_key = f"url:{url}"
    else:
        uploaded_file = st.file_uploader("Upload a document", type=["pdf", "txt", "md"])
        if uploaded_file:
            data = uploaded_file.getvalue()
            source_key = "file:" + hashlib.sha256(data).hexdigest()

    if source_key and source_key not in st.session_state.collections:
        try:
            with st.spinner("Loading document and indexing via OpenRouter embeddings..."):
                if input_option == "URL":
                    docs = load_documents(url, is_url=True)
                else:
                    docs = load_uploaded_document(uploaded_file.name, data)
                collection, chunk_count, dimension = build_index(
                    api_key=config["api_key"],
                    embedding_model=config["embedding_model"],
                    qdrant_url=config["qdrant_url"],
                    qdrant_api_key=config["qdrant_api_key"],
                    source_key=source_key,
                    documents=docs,
                )
            st.session_state.collections[source_key] = collection
            st.session_state.chunk_counts[source_key] = chunk_count
            st.success(
                f"Indexed {chunk_count} chunks ({dimension}-dim) into Qdrant collection `{collection}`"
            )
        except Exception as error:
            st.error(f"Indexing failed: {error}")

    if source_key:
        config["collection_name"] = st.session_state.collections.get(source_key)
        chunk_count = st.session_state.chunk_counts.get(source_key)
        if chunk_count:
            st.caption(f"{chunk_count} chunks indexed and ready for retrieval.")

    app = build_graph()

    st.title("🔄 Corrective RAG Agent")
    st.caption("OpenRouter (chat, embeddings, web search) · Qdrant (local vector store) · LangGraph")
    st.text("A possible query: What are the experiment results and ablation studies in this research paper?")

    user_question = st.text_input("Please enter your question:")
    if not user_question:
        return

    if not config["collection_name"]:
        st.warning("Index a document first before asking a question.")
        return

    inputs = {"keys": {"question": user_question, "config": config}}
    final_state: Dict[str, Any] | None = None
    for output in app.stream(inputs):
        for key, value in output.items():
            final_state = value["keys"]
            with st.expander(f"Step '{key}':"):
                st.text(pprint.pformat(format_state(value["keys"]), indent=2, width=80))

    final_generation = (final_state or {}).get("generation", "No final generation produced.")
    st.subheader("Final Generation:")
    st.write(final_generation)


if __name__ == "__main__":
    main()
