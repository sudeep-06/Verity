"""UI smoke tests with Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import pipeline, providers, store
from app.embeddings import local_embed
from app.ingest import Chunk

APP_FILE = str(Path(__file__).resolve().parents[1] / "corrective_rag.py")


def _new_app() -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    return at


def test_landing_page_renders_with_how_it_works_button():
    at = _new_app()
    assert not at.exception
    labels = [button.label for button in at.button]
    assert "How it works" in labels
    assert "Get started" in labels
    assert any("Answers that check" in markdown.value for markdown in at.markdown)


def test_how_it_works_dialog_opens_without_error():
    at = _new_app()
    at.button(key="hero_how_it_works").click().run()
    assert not at.exception
    all_text = " ".join(markdown.value for markdown in at.markdown)
    assert "From question to a checked answer" in all_text
    assert "Recover when evidence is weak" in all_text


def test_navigation_reaches_all_pages():
    at = _new_app()

    at.button(key="nav_settings").click().run()
    assert not at.exception
    assert any("Providers &amp; settings" in markdown.value or "Providers & settings" in markdown.value for markdown in at.markdown)
    assert len(at.selectbox) >= 3

    at.button(key="nav_sources").click().run()
    assert not at.exception
    assert any("Your sources" in markdown.value for markdown in at.markdown)

    at.button(key="nav_ask").click().run()
    assert not at.exception
    assert any("Ask Verity" in markdown.value for markdown in at.markdown)

    at.button(key="nav_home").click().run()
    assert not at.exception
    assert any("Answers that check" in markdown.value for markdown in at.markdown)


def test_switching_provider_updates_model_and_shows_key_field():
    at = _new_app()
    at.button(key="nav_settings").click().run()
    assert not at.exception

    at.selectbox(key="llm_provider").set_value("anthropic").run()
    assert not at.exception
    assert at.session_state["llm_model"] == "claude-sonnet-5-6"
    assert any("Anthropic" in box.label for box in at.text_input)


def test_ask_page_answers_with_sources_using_configured_provider(monkeypatch, tmp_path):
    db_url = f"sqlite:///{tmp_path}/ui.sqlite"
    engine = store.get_engine(db_url)
    workspace = "uitest"
    chunks_list = [
        Chunk(
            index=0,
            page=1,
            text="Corrective RAG grades every retrieved passage for relevance before answering.",
        ),
        Chunk(
            index=1,
            page=2,
            text="When evidence is weak, the system rewrites the query and searches the web.",
        ),
    ]
    store.add_source(
        engine,
        workspace=workspace,
        title="Corrective RAG notes",
        source="https://example.com/corrective-rag",
        kind="web",
        chunks_list=chunks_list,
        vectors=local_embed([chunk.text for chunk in chunks_list]),
        signature="local:hash-768",
    )

    def fake_complete_chat(settings, messages, system=None, max_tokens=2048):
        assert system == pipeline.GRADE_SYSTEM_PROMPT
        return '{"score": "yes"}'

    def fake_stream_chat(settings, messages, system=None, max_tokens=2048):
        yield "Corrective RAG grades passages before answering [1]."

    monkeypatch.setattr(providers, "complete_chat", fake_complete_chat)
    monkeypatch.setattr(providers, "stream_chat", fake_stream_chat)

    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.session_state["db_url"] = db_url
    at.session_state["workspace"] = workspace
    at.session_state["llm_provider"] = "openrouter"
    at.session_state["llm_model"] = "openai/gpt-6.2-sol"
    at.session_state["key_openrouter"] = "test-key"
    at.session_state["embed_provider"] = "local"
    at.session_state["search_provider"] = "off"
    at.session_state["page"] = "ask"
    at.run()
    assert not at.exception
    assert len(at.text_area) == 1

    at.text_area(key="question_input").set_value(
        "How does corrective RAG grade passages and recover when evidence is weak?"
    ).run()
    at.button(key="ask_submit").click().run()
    assert not at.exception

    history = at.session_state["ask_history"]
    assert len(history) == 1
    entry = history[0]
    assert entry["mode"] == "local"
    assert "Corrective RAG grades passages before answering" in entry["answer"]
    assert entry["sources"] and entry["sources"][0]["source"] == "https://example.com/corrective-rag"
    assert entry["sources"][0]["title"] == "Corrective RAG notes"
    all_text = " ".join(markdown.value for markdown in at.markdown)
    assert "Grounded in your sources" in all_text
    expander_labels = [expander.label for expander in at.expander]
    assert "Retrieval" in expander_labels
    assert "Relevance grading" in expander_labels
    assert "Answer synthesis" in expander_labels
