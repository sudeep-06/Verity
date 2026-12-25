"""Unit tests for the provider-agnostic corrective RAG core."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app import ingest, pipeline, providers, retrieval, store
from app.embeddings import local_embed, local_embed_one
from app.settings import Settings


def make_settings(**overrides) -> Settings:
    base = dict(
        llm_provider="openrouter",
        llm_key="test-key",
        llm_model="openai/gpt-6.2-sol",
        embed_provider="local",
        search_provider="off",
    )
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------------------
# Settings and provider flexibility
# ---------------------------------------------------------------------------


def test_default_one_key_setup_is_valid():
    settings = Settings(
        llm_provider="openrouter", llm_key="test-key", search_key="test-key"
    )
    assert settings.provider_id("llm") == "openrouter"
    assert settings.provider_id("embed") == "local"
    assert settings.embedding_signature == "local:hash-768"
    assert settings.provider_id("search") == "openrouter"
    assert settings.effective_search_model() == "openai/gpt-6.2-sol"
    assert settings.missing_settings() == []


def test_any_answer_provider_is_valid_with_local_embeddings():
    for provider in [
        "openrouter",
        "openai",
        "anthropic",
        "google",
        "groq",
        "mistral",
        "deepseek",
        "xai",
        "together",
    ]:
        settings = make_settings(llm_provider=provider, llm_key="k")
        assert settings.missing_settings() == [], provider
        if provider == "anthropic":
            assert settings.effective_llm_base_url() == ""
        else:
            assert settings.effective_llm_base_url().startswith("http")


def test_missing_settings_report_keys_and_custom_base_url():
    settings = make_settings(llm_provider="openai", llm_key="")
    problems = settings.missing_settings()
    assert any("OpenAI" in problem and "API key" in problem for problem in problems)

    custom = Settings(
        llm_provider="custom",
        llm_model="my-model",
        llm_base_url="http://localhost:9000/v1",
        embed_provider="custom",
        embed_model="my-embed",
        embed_base_url="http://localhost:9000/v1",
        search_provider="off",
    )
    assert custom.missing_settings() == []

    missing_url = Settings(
        llm_provider="custom", llm_model="my-model", search_provider="off"
    )
    assert any("base URL" in problem for problem in missing_url.missing_settings())


def test_ollama_and_custom_do_not_require_keys():
    settings = Settings(llm_provider="ollama", search_provider="off")
    assert settings.missing_settings() == []
    assert settings.effective_llm_base_url() == "http://localhost:11434/v1"


def test_search_provider_variants():
    assert make_settings(search_provider="tavily", search_key="").missing_settings() == []
    assert make_settings(search_provider="duckduckgo").missing_settings() == []
    assert make_settings(search_provider="off").missing_settings() == []
    openrouter_search = make_settings(search_provider="openrouter", search_key="")
    assert any("OpenRouter Web Search" in problem for problem in openrouter_search.missing_settings(("search",)))
    # Ask only needs the answer model and embeddings; search failures are not blocking.
    assert openrouter_search.missing_settings(("llm", "embed")) == []


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def test_clean_text_collapses_whitespace():
    assert ingest.clean_text("Hello\r\n  world\t\tagain") == "Hello\nworld again"
    assert ingest.clean_text("  a  b  ") == "a b"


def test_chunk_text_limits_and_overlap():
    sentence = "Corrective RAG grades retrieved passages before writing an answer."
    text = " ".join([sentence] * 80)
    chunks = ingest.chunk_text(text, max_chars=400, overlap=80)
    assert len(chunks) > 3
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert chunks[0][-30:] in chunks[1] or chunks[0][-20:] in chunks[1]


def test_chunk_text_handles_long_unbroken_text():
    chunks = ingest.chunk_text("a" * 2500, max_chars=500, overlap=50)
    assert len(chunks) >= 5
    assert all(len(chunk) <= 550 for chunk in chunks)


def test_chunk_document_keeps_page_numbers():
    document = ingest.LoadedDocument(
        title="paper.pdf",
        source="paper.pdf",
        kind="pdf",
        pages=[
            ingest.LoadedPage(page=1, text="First page sentence. " * 60),
            ingest.LoadedPage(page=2, text="Second page sentence. " * 20),
        ],
    )
    chunks = ingest.chunk_document(document, max_chars=500, overlap=50)
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_html_to_document_extracts_title_and_body():
    markup = """
    <html><head><title>Corrective RAG Notes</title>
    <style>body { color: red; }</style></head>
    <body><nav>Menu</nav><article><h1>Grading</h1>
    <p>Every passage is graded for relevance.</p>
    <script>alert('x')</script></article></body></html>
    """
    document = ingest.html_to_document(markup, "https://example.com/notes")
    assert document.title == "Corrective RAG Notes"
    assert document.kind == "web"
    text = document.pages[0].text
    assert "Every passage is graded for relevance." in text
    assert "alert" not in text and "color: red" not in text


def test_load_url_reads_html(monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {"Content-Type": "text/html; charset=utf-8"}
        content = b"<html><head><title>Example Page</title></head><body><p>Useful text here.</p></body></html>"
        text = content.decode("utf-8")

    def fake_get(url, timeout=None, headers=None):
        return FakeResponse()

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    document = ingest.load_url("https://example.com/page")
    assert document.title == "Example Page"
    assert "Useful text here." in document.pages[0].text


def test_load_url_rejects_bad_input_and_http_errors(monkeypatch):
    with pytest.raises(ingest.IngestError):
        ingest.load_url("not-a-url")

    class FakeResponse:
        status_code = 404
        headers = {}
        content = b"missing"
        text = "missing"

    monkeypatch.setattr(ingest.requests, "get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(ingest.IngestError):
        ingest.load_url("https://example.com/missing")


def test_load_uploaded_text_and_markdown():
    document = ingest.load_uploaded("notes.txt", b"Alpha beta gamma.")
    assert document.title == "notes.txt"
    assert document.kind == "file"
    assert document.pages[0].text == "Alpha beta gamma."
    markdown = ingest.load_uploaded("readme.md", b"# Title\n\nSome markdown text.")
    assert markdown.pages[0].text.startswith("# Title")
    with pytest.raises(ingest.IngestError):
        ingest.load_uploaded("image.png", b"123")
    with pytest.raises(ingest.IngestError):
        ingest.load_uploaded("empty.txt", b"   ")


# ---------------------------------------------------------------------------
# Offline embeddings
# ---------------------------------------------------------------------------


def test_local_embeddings_are_deterministic_and_normalised():
    first = local_embed_one("Corrective retrieval with grading")
    second = local_embed_one("Corrective retrieval with grading")
    assert first == second
    assert len(first) == 768
    assert pytest.approx(float(np.linalg.norm(first)), rel=1e-6) == 1.0
    assert local_embed([]) == []


def test_local_embeddings_prefer_related_text():
    query = "corrective rag grades passages and rewrites weak queries"
    related = "Corrective RAG grades retrieved passages and rewrites weak queries before web search."
    unrelated = "Bananas grow in tropical climates and are yellow when ripe."
    query_vec = np.array(local_embed_one(query))
    related_vec = np.array(local_embed_one(related))
    unrelated_vec = np.array(local_embed_one(unrelated))
    assert float(query_vec @ related_vec) > float(query_vec @ unrelated_vec)


# ---------------------------------------------------------------------------
# Retrieval primitives, storage and vector search
# ---------------------------------------------------------------------------


def test_cosine_scores_handles_zero_vectors():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    sims = retrieval.cosine_scores([1.0, 0.0], matrix)
    assert sims.tolist() == [1.0, 0.0, 0.0]


def _seed(engine, workspace="test", settings=None, title="Corrective RAG", source="https://example.com/corrective-rag", kind="web", texts=None):
    settings = settings or make_settings()
    texts = texts or [
        "Corrective RAG grades every retrieved passage for relevance. When evidence is weak, the system rewrites the query and runs a web search.",
        "The final answer cites the evidence passages with numbered references.",
    ]
    chunks_list = [ingest.Chunk(index=i, page=None, text=text) for i, text in enumerate(texts)]
    vectors = providers.embed_texts(settings, [chunk.text for chunk in chunks_list])
    return store.add_source(
        engine,
        workspace=workspace,
        title=title,
        source=source,
        kind=kind,
        chunks_list=chunks_list,
        vectors=vectors,
        signature=settings.embedding_signature,
        replace=True,
    )


def test_store_add_list_delete_and_signature_filter(tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings()
    _seed(engine, workspace="alpha", settings=settings)
    _seed(
        engine,
        workspace="alpha",
        settings=settings,
        title="Bananas",
        source="bananas.txt",
        kind="file",
        texts=["Bananas are yellow fruits that grow in tropical climates."],
    )

    sources = store.list_sources(engine, "alpha")
    assert len(sources) == 2
    assert all(source["chunk_count"] > 0 for source in sources)
    assert store.list_sources(engine, "beta") == []
    assert len(store.fetch_chunks(engine, "alpha", settings.embedding_signature)) == 3
    assert store.fetch_chunks(engine, "alpha", "other:model") == []
    assert store.signature_counts(engine, "alpha") == {"local:hash-768": 2}

    source_id = sources[0]["id"]
    assert store.delete_source(engine, "alpha", source_id) is True
    assert len(store.list_sources(engine, "alpha")) == 1
    assert store.delete_source(engine, "alpha", 99999) is False
    assert store.delete_all_sources(engine, "alpha") == 1
    assert store.list_sources(engine, "alpha") == []


def test_store_replaces_same_source_on_reindex(tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings()
    _seed(engine, workspace="test", settings=settings, texts=["First version of the passage."])
    _seed(engine, workspace="test", settings=settings, texts=["Second version. More detail."])
    sources = store.list_sources(engine, "test")
    assert len(sources) == 1
    assert sources[0]["chunk_count"] == 1
    rows = store.source_chunks(engine, "test", sources[0]["id"])
    assert rows[0]["text"] == "Second version. More detail."


def test_retrieve_finds_relevant_source_with_scores(tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings()
    _seed(engine, workspace="test", settings=settings)
    _seed(
        engine,
        workspace="test",
        settings=settings,
        title="Fruit facts",
        source="fruit.txt",
        kind="file",
        texts=[
            "Bananas are yellow fruits that grow in tropical climates.",
            "The Pacific Ocean is the largest ocean on Earth.",
        ],
    )

    documents, diagnostics = retrieval.retrieve(
        engine,
        "test",
        "How does corrective RAG grade passages and recover when evidence is weak?",
        settings,
    )
    assert diagnostics["warnings"] == []
    assert diagnostics["chunks_searched"] == 4
    assert documents
    assert documents[0]["source"] == "https://example.com/corrective-rag"
    assert documents[0]["score"] > 0
    assert len(documents) <= settings.top_k


def test_retrieve_warns_on_embedding_signature_mismatch(tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    _seed(engine, workspace="test")
    settings = make_settings(
        embed_provider="openai",
        embed_model="text-embedding-3-small",
        embed_key="sk-test",
    )
    documents, diagnostics = retrieval.retrieve(engine, "test", "What is corrective RAG?", settings)
    assert documents == []
    assert any("Re-index" in warning or "re-index" in warning for warning in diagnostics["warnings"])


def test_retrieve_on_empty_workspace_warns(tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    documents, diagnostics = retrieval.retrieve(engine, "empty", "Any question?", make_settings())
    assert documents == []
    assert any("No sources" in warning for warning in diagnostics["warnings"])


def test_reindex_updates_source_signature(tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings()
    _seed(engine, workspace="test", settings=settings)
    _seed(
        engine,
        workspace="test",
        settings=settings,
        title="Bananas",
        source="bananas.txt",
        kind="file",
        texts=["Bananas are yellow."],
    )
    source = next(item for item in store.list_sources(engine, "test") if item["source"] == "bananas.txt")
    rows = store.source_chunks(engine, "test", source["id"])
    vectors = local_embed([row["text"] for row in rows])
    assert store.update_source_embeddings(engine, "test", source["id"], vectors, "local:hash-768-v2")
    needing = store.sources_needing_reindex(engine, "test", "local:hash-768-v2")
    assert [item["id"] for item in needing] == [
        item["id"]
        for item in store.list_sources(engine, "test")
        if item["id"] != source["id"]
    ]


# ---------------------------------------------------------------------------
# Corrective pipeline helpers
# ---------------------------------------------------------------------------


def test_parse_grade_variants():
    assert pipeline.parse_grade('{"score": "yes"}') is True
    assert pipeline.parse_grade('```json\n{"score": "no"}\n```') is False
    assert pipeline.parse_grade('Sure: {"score": "NO"}') is False
    assert pipeline.parse_grade("yes") is True
    assert pipeline.parse_grade("no") is False
    assert pipeline.parse_grade("I cannot decide") is None
    assert pipeline.parse_grade("") is None


def test_build_generation_messages_and_collect_sources():
    documents = [
        {
            "title": "paper.pdf",
            "source": "paper.pdf",
            "kind": "pdf",
            "page": 2,
            "text": "RRF fuses rankings.",
        },
        {
            "title": "paper.pdf",
            "source": "paper.pdf",
            "kind": "pdf",
            "page": 3,
            "text": "Another passage.",
        },
    ]
    messages, system = pipeline.build_generation_messages("What does RRF do?", documents)
    content = messages[0]["content"]
    assert "[1] paper.pdf (page 2)" in content
    assert "Question: What does RRF do?" in content
    assert "[1]" in system and "cite" in system.lower()

    general_messages, general_system = pipeline.build_generation_messages("What is 2+2?", [])
    assert general_messages == [{"role": "user", "content": "What is 2+2?"}]
    assert "general" in general_system.lower() and "not based on the indexed sources" in general_system.lower()

    sources = pipeline.collect_sources(documents)
    assert len(sources) == 1
    assert sources[0]["page"] == 2


def _run_pipeline(engine, workspace, question, settings):
    events = list(pipeline.run_corrective_rag(engine, workspace, question, settings))
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "final"
    return events, events[-1][1]


def test_pipeline_local_grounded_path_skips_recovery(monkeypatch, tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings()
    _seed(engine, workspace="test", settings=settings)

    def fake_complete(settings, messages, system=None, max_tokens=2048):
        if system == pipeline.REWRITE_SYSTEM_PROMPT:
            raise AssertionError("rewrite must not run when evidence is sufficient")
        assert system == pipeline.GRADE_SYSTEM_PROMPT
        return '{"score": "yes"}'

    def fake_stream(settings, messages, system=None, max_tokens=2048):
        yield "Corrective RAG grades passages [1]."

    def fake_search(*args, **kwargs):
        raise AssertionError("web search must not run when evidence is sufficient")

    monkeypatch.setattr(providers, "complete_chat", fake_complete)
    monkeypatch.setattr(providers, "stream_chat", fake_stream)
    monkeypatch.setattr(providers, "web_search", fake_search)

    events, final = _run_pipeline(
        engine,
        "test",
        "How does corrective RAG grade passages and recover when evidence is weak?",
        settings,
    )
    assert final["mode"] == "local"
    assert "Corrective RAG grades passages" in final["answer"]
    assert final["sources"][0]["title"] == "Corrective RAG"
    assert [step["node"] for step in final["trace"]] == [
        "retrieve",
        "grade_documents",
        "generate",
    ]
    tokens = [payload for kind, payload in events if kind == "token"]
    assert "".join(tokens) == "Corrective RAG grades passages [1]."
    assert any(kind == "status" for kind, _ in events)


def test_pipeline_weak_evidence_rewrites_and_uses_web(monkeypatch, tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings(search_provider="tavily", search_key="")
    _seed(
        engine,
        workspace="test",
        settings=settings,
        title="Fruit facts",
        source="fruit.txt",
        kind="file",
        texts=["Bananas are yellow fruits that grow in tropical climates."],
    )
    searches = []

    def fake_complete(settings, messages, system=None, max_tokens=2048):
        if system == pipeline.GRADE_SYSTEM_PROMPT:
            return '{"score": "no"}'
        if system == pipeline.REWRITE_SYSTEM_PROMPT:
            return "capital of France current"
        raise AssertionError(f"unexpected system prompt: {system}")

    def fake_search(settings, query, max_results=3):
        searches.append(query)
        return [
            {
                "title": "France facts",
                "source": "https://example.com/france",
                "text": "Paris is the capital of France.",
                "kind": "web",
                "provider": "Tavily",
            }
        ]

    def fake_stream(settings, messages, system=None, max_tokens=2048):
        assert "Paris is the capital of France." in messages[0]["content"]
        yield "Paris is the capital of France [1]."

    monkeypatch.setattr(providers, "complete_chat", fake_complete)
    monkeypatch.setattr(providers, "web_search", fake_search)
    monkeypatch.setattr(providers, "stream_chat", fake_stream)

    _, final = _run_pipeline(engine, "test", "What is the capital of France?", settings)
    assert final["mode"] == "web"
    assert final["rewritten_query"] == "capital of France current"
    assert searches == ["capital of France current"]
    assert final["sources"][0]["source"] == "https://example.com/france"
    assert final["sources"][0]["kind"] == "web"
    nodes = [step["node"] for step in final["trace"]]
    assert "transform_query" in nodes and "web_search" in nodes
    assert nodes[-1] == "generate"


def test_pipeline_local_weak_keeps_best_local_evidence(monkeypatch, tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings(search_provider="duckduckgo")
    _seed(
        engine,
        workspace="test",
        settings=settings,
        title="Fruit facts",
        source="fruit.txt",
        kind="file",
        texts=["Bananas are yellow tropical fruits with potassium."],
    )

    def fake_complete(settings, messages, system=None, max_tokens=2048):
        if system == pipeline.GRADE_SYSTEM_PROMPT:
            return '{"score": "no"}'
        return "banana nutrition"

    def fake_search(settings, query, max_results=3):
        return []

    def fake_stream(settings, messages, system=None, max_tokens=2048):
        yield "No strong evidence was found about bananas [1]."

    monkeypatch.setattr(providers, "complete_chat", fake_complete)
    monkeypatch.setattr(providers, "web_search", fake_search)
    monkeypatch.setattr(providers, "stream_chat", fake_stream)

    _, final = _run_pipeline(engine, "test", "bananas yellow tropical fruits", settings)
    assert final["mode"] == "local_weak"
    assert final["sources"][0]["source"] == "fruit.txt"
    assert any("no web results" in warning for warning in final["warnings"])


def test_pipeline_general_fallback_when_no_evidence(monkeypatch, tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings(search_provider="tavily", search_key="")

    def fake_complete(settings, messages, system=None, max_tokens=2048):
        assert system == pipeline.REWRITE_SYSTEM_PROMPT
        return "capital of France current"

    def fake_search(settings, query, max_results=3):
        raise providers.ProviderError("network down")

    def fake_stream(settings, messages, system=None, max_tokens=2048):
        assert system == pipeline.GENERAL_SYSTEM_PROMPT
        yield "Paris is the capital of France."

    monkeypatch.setattr(providers, "complete_chat", fake_complete)
    monkeypatch.setattr(providers, "web_search", fake_search)
    monkeypatch.setattr(providers, "stream_chat", fake_stream)

    _, final = _run_pipeline(engine, "empty", "What is the capital of France?", settings)
    assert final["mode"] == "general"
    assert final["sources"] == []
    assert "Paris is the capital of France." in final["answer"]
    assert any("Web search failed" in warning for warning in final["warnings"])
    assert [step["node"] for step in final["trace"]] == [
        "retrieve",
        "grade_documents",
        "transform_query",
        "web_search",
        "generate",
    ]


def test_pipeline_keeps_passages_when_grading_is_unclear(monkeypatch, tmp_path):
    engine = store.get_engine(f"sqlite:///{tmp_path}/kb.sqlite")
    settings = make_settings()
    _seed(engine, workspace="test", settings=settings)

    def fake_complete(settings, messages, system=None, max_tokens=2048):
        return "I am not sure how to grade this."

    def fake_stream(settings, messages, system=None, max_tokens=2048):
        yield "An answer with a caveat [1]."

    monkeypatch.setattr(providers, "complete_chat", fake_complete)
    monkeypatch.setattr(providers, "stream_chat", fake_stream)
    monkeypatch.setattr(providers, "web_search", lambda *a, **k: [])

    _, final = _run_pipeline(
        engine, "test", "How does corrective RAG grade passages for relevance?", settings
    )
    assert final["mode"] == "local"
    assert any("Relevance grading failed" in warning for warning in final["warnings"])
    graded = next(step for step in final["trace"] if step["node"] == "grade_documents")
    assert graded["kept"] >= 1 and graded["graded"][0]["decision"] == "error"


# ---------------------------------------------------------------------------
# Web search providers
# ---------------------------------------------------------------------------


def test_parse_ddg_html_handles_lite_and_html_layouts():
    lite = """
    <table>
      <tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=abc" class='result-link'>Example A</a></td></tr>
      <tr><td class='result-snippet'>Snippet for A.</td></tr>
    </table>
    """
    documents = providers._parse_ddg_html(lite, 3)
    assert documents[0]["title"] == "Example A"
    assert documents[0]["source"] == "https://example.com/a"
    assert "Snippet for A." in documents[0]["text"]
    assert documents[0]["provider"] == "DuckDuckGo"

    html = """
    <div class="result web-result">
      <a class="result__a" href="https://example.com/b">Example B</a>
      <a class="result__snippet">Snippet for B.</a>
    </div>
    """
    docs = providers._parse_ddg_html(html, 1)
    assert len(docs) == 1
    assert docs[0]["source"] == "https://example.com/b"


def test_tavily_keyless_and_keyed_headers(monkeypatch):
    captured = []

    def fake_post_json(label, url, headers, payload, timeout=120):
        captured.append({"label": label, "url": url, "headers": headers, "payload": payload})
        return {
            "results": [
                {"title": "T1", "url": "https://example.com/1", "content": "C1", "score": 0.9},
                {"title": "T2", "url": "https://example.com/2", "content": "C2", "score": 0.5},
            ]
        }

    monkeypatch.setattr(providers, "_post_json", fake_post_json)
    keyless = make_settings(search_provider="tavily", search_key="")
    docs = providers.web_search(keyless, "corrective rag", max_results=2)
    assert captured[0]["url"] == "https://api.tavily.com/search"
    assert captured[0]["headers"]["X-Tavily-Access-Mode"] == "keyless"
    assert "Authorization" not in captured[0]["headers"]
    assert captured[0]["payload"] == {"query": "corrective rag", "max_results": 2, "search_depth": "basic"}
    assert [doc["source"] for doc in docs] == ["https://example.com/1", "https://example.com/2"]
    assert docs[0]["kind"] == "web"

    keyed = make_settings(search_provider="tavily", search_key="tvly-secret")
    providers.web_search(keyed, "corrective rag", max_results=1)
    assert captured[1]["headers"]["Authorization"] == "Bearer tvly-secret"
    assert "X-Tavily-Access-Mode" not in captured[1]["headers"]


def test_openrouter_web_search_parses_citations_and_fallback(monkeypatch):
    captured = {}

    def fake_post_json(label, url, headers, payload, timeout=120):
        captured.update({"url": url, "payload": payload, "headers": headers})
        return {
            "choices": [
                {
                    "message": {
                        "content": "Answer text.",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://example.com/a",
                                    "title": "Citation A",
                                    "content": "Snippet A",
                                },
                            },
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://example.com/a",
                                    "title": "Duplicate A",
                                    "content": "Duplicate",
                                },
                            },
                        ],
                    }
                }
            ]
        }

    monkeypatch.setattr(providers, "_post_json", fake_post_json)
    settings = make_settings(search_provider="openrouter", search_key="or-key")
    docs = providers.web_search(settings, "what is self-RAG", max_results=3)
    assert captured["url"].endswith("/chat/completions")
    assert captured["payload"]["plugins"] == [{"id": "web", "max_results": 3}]
    assert captured["payload"]["model"] == "openai/gpt-6.2-sol"
    assert captured["headers"]["Authorization"] == "Bearer or-key"
    assert len(docs) == 1
    assert docs[0]["source"] == "https://example.com/a"
    assert docs[0]["provider"] == "OpenRouter Web Search"

    monkeypatch.setattr(
        providers,
        "_post_json",
        lambda *a, **k: {"choices": [{"message": {"content": "Only an answer, no annotations."}}]},
    )
    fallback = providers.web_search(settings, "what is self-RAG", max_results=3)
    assert len(fallback) == 1
    assert "Only an answer" in fallback[0]["text"]


def test_web_search_off_returns_empty():
    assert providers.web_search(make_settings(search_provider="off"), "anything") == []


# ---------------------------------------------------------------------------
# Chat streaming, embeddings and model discovery
# ---------------------------------------------------------------------------


def test_openai_compatible_stream(monkeypatch):
    calls = {"init": [], "create": []}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            calls["init"].append(kwargs)

            class Completions:
                def create(self, **create_kwargs):
                    calls["create"].append(create_kwargs)
                    events = []
                    for text in ["Corrective ", "answer", None]:
                        delta = SimpleNamespace(content=text)
                        events.append(SimpleNamespace(choices=[SimpleNamespace(delta=delta)]))
                    return iter(events)

            self.chat = SimpleNamespace(completions=Completions())

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    settings = make_settings()
    text = providers.complete_chat(
        settings, [{"role": "user", "content": "Hi"}], system="Be brief."
    )
    assert text == "Corrective answer"
    assert calls["init"][0]["base_url"] == "https://openrouter.ai/api/v1"
    assert calls["create"][0]["model"] == "openai/gpt-6.2-sol"
    assert calls["create"][0]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert "HTTP-Referer" in calls["init"][0]["default_headers"]


def test_anthropic_stream_without_temperature(monkeypatch):
    recorded = {}

    class FakeStream:
        text_stream = iter(["Claude ", "answer"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeMessages:
        def stream(self, **kwargs):
            recorded.update(kwargs)
            return FakeStream()

    class FakeAnthropic:
        def __init__(self, **kwargs):
            recorded["client"] = kwargs
            self.messages = FakeMessages()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    settings = make_settings(llm_provider="anthropic", llm_key="ant-key", llm_model="")
    text = providers.complete_chat(
        settings, [{"role": "user", "content": "Hi"}], system="Be brief."
    )
    assert text == "Claude answer"
    assert recorded["model"] == "claude-sonnet-5-6"
    assert recorded["system"] == "Be brief."
    assert "temperature" not in recorded
    assert recorded["client"]["api_key"] == "ant-key"


def test_embedding_batches_and_google_embedding_2_is_sequential(monkeypatch):
    calls = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

            class Embeddings:
                def create(inner_self, model, input):
                    calls.append(list(input))
                    data = [
                        SimpleNamespace(index=i, embedding=[float(len(text)), 1.0])
                        for i, text in enumerate(input)
                    ]
                    return SimpleNamespace(data=list(reversed(data)))

            self.embeddings = Embeddings()

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)

    openai_settings = make_settings(
        embed_provider="openai", embed_model="text-embedding-3-small", embed_key="sk-test"
    )
    vectors = providers.embed_texts(openai_settings, ["one", "three", "longer text"])
    assert calls == [["one", "three", "longer text"]]
    assert vectors == [[3.0, 1.0], [5.0, 1.0], [11.0, 1.0]]

    calls.clear()
    google_settings = make_settings(
        embed_provider="google", embed_model="gemini-embedding-2", embed_key="g-key"
    )
    providers.embed_texts(google_settings, ["a", "bb"])
    assert calls == [["a"], ["bb"]]


def test_fetch_models_openrouter_embeddings_endpoint(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200
        reason = "OK"

        def json(self):
            return {
                "data": [
                    {"id": "openai/text-embedding-3-small"},
                    {"id": "qwen/qwen3-embedding-8b"},
                ]
            }

    def fake_get(url, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        return FakeResponse()

    monkeypatch.setattr(providers.requests, "get", fake_get)
    settings = make_settings(
        embed_provider="openrouter", embed_key="or-key", embed_model="openai/text-embedding-3-small"
    )
    models = providers.fetch_models(settings, "embed")
    assert captured["url"] == "https://openrouter.ai/api/v1/embeddings/models"
    assert captured["headers"]["Authorization"] == "Bearer or-key"
    assert models == ["openai/text-embedding-3-small", "qwen/qwen3-embedding-8b"]


def test_fetch_models_for_local_embedder_and_anthropic(monkeypatch):
    assert providers.fetch_models(make_settings(), "embed") == ["hash-768"]

    class FakeModels:
        def list(self, limit=100):
            return SimpleNamespace(
                data=[SimpleNamespace(id="claude-sonnet-5-6"), SimpleNamespace(id="claude-haiku-5-5")]
            )

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.models = FakeModels()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    settings = make_settings(llm_provider="anthropic", llm_key="ant-key", llm_model="")
    assert providers.fetch_models(settings, "llm") == ["claude-sonnet-5-6", "claude-haiku-5-5"]


def test_fetch_models_requires_key_when_needed():
    with pytest.raises(providers.ProviderError):
        providers.fetch_models(make_settings(llm_provider="openai", llm_key=""), "llm")
