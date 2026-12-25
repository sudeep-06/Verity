"""Ask page: run the corrective RAG loop, stream answers, show trace and sources."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app import pipeline, store
from app.settings import Settings
from .common import build_settings, esc, go, render_empty_card, render_page_head

STARTER_PROMPTS = [
    "Summarize the key points",
    "What are the main findings?",
    "What are the limitations?",
]

MODE_BADGE_CLASSES = {
    "local": "grounded",
    "web": "web",
    "local_weak": "local_weak",
    "general": "general",
    "error": "error",
}


def _shorten(text: str, limit: int = 280) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def _clean_snippet(text: str) -> str:
    """Strip web-search scaffolding and markup so trace snippets stay readable."""
    cleaned = str(text or "")
    if cleaned.startswith("Title:") and "\nContent:" in cleaned:
        cleaned = cleaned.split("\nContent:", 1)[1]
    cleaned = html.unescape(cleaned)
    return " ".join(cleaned.split())


def _doc_card(document: dict[str, Any], limit: int = 300, decision: str | None = None) -> str:
    title = esc(document.get("title") or "Untitled passage")
    source = str(document.get("source") or "")
    page = document.get("page")
    text = document.get("text") or document.get("snippet") or ""
    snippet = esc(_shorten(_clean_snippet(text), limit))
    if source.startswith(("http://", "https://")):
        shown = _shorten(source, 70)
        source_html = (
            f'<a href="{esc(source)}" target="_blank" rel="noopener noreferrer">{esc(shown)}</a>'
        )
    else:
        source_html = esc(source or "local source")
    if page:
        source_html += f" · page {int(page)}"
    score = document.get("score")
    if isinstance(score, (int, float)):
        source_html += f" · score {float(score):.3f}"
    badge = ""
    if decision == "yes":
        badge = ' <span class="badge ok">relevant</span>'
    elif decision == "no":
        badge = ' <span class="badge warn">not relevant</span>'
    elif decision == "error":
        badge = ' <span class="badge warn">kept · grading error</span>'
    return (
        '<div class="doc-item">'
        f'<div class="doc-item-head"><span class="doc-item-title">{title}</span>{badge}</div>'
        f'<div class="doc-item-source">{source_html}</div>'
        f'<div class="doc-item-snippet">{snippet}</div>'
        "</div>"
    )


def _source_chip(source: dict[str, Any]) -> str:
    title = _shorten(source.get("title") or source.get("source") or "Source", 46)
    page = source.get("page")
    label = title + (f" · page {int(page)}" if page else "")
    href = str(source.get("source") or "")
    if href.startswith(("http://", "https://")):
        return (
            f'<a class="source-chip" href="{esc(href)}" target="_blank" '
            f'rel="noopener noreferrer" title="{esc(href)}">{esc(label)}</a>'
        )
    return f'<span class="source-chip" title="{esc(href)}">{esc(label)}</span>'


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    chips = "".join(_source_chip(source) for source in sources)
    st.markdown(
        '<div class="answer-sources"><span class="src-label">Sources</span>' + chips + "</div>",
        unsafe_allow_html=True,
    )


def _render_trace(entry: dict[str, Any]) -> None:
    for step in entry.get("trace") or []:
        node = step.get("node")
        if node == "retrieve":
            docs = step.get("documents") or []
            with st.expander("Retrieval", expanded=False):
                pills = (
                    f'<span class="trace-pill accent">{len(docs)} passages retrieved</span>'
                    f'<span class="trace-pill">top {int(step.get("top_k") or 0)} nearest vectors</span>'
                    f'<span class="trace-pill">{esc(step.get("embedding_provider"))} · {esc(step.get("embedding_model"))}</span>'
                )
                cards = "".join(_doc_card(doc, 300) for doc in docs)
                if not cards:
                    cards = '<div class="doc-item-snippet">No passages were retrieved from the indexed sources.</div>'
                st.markdown(f'<div class="trace-summary">{pills}</div>{cards}', unsafe_allow_html=True)

        elif node == "grade_documents":
            graded = step.get("graded") or []
            weak = bool(step.get("weak"))
            with st.expander("Relevance grading", expanded=False):
                pills = (
                    f'<span class="trace-pill good">{int(step.get("kept") or 0)} relevant</span>'
                    f'<span class="trace-pill">{int(step.get("filtered") or 0)} filtered</span>'
                )
                if weak:
                    pills += '<span class="trace-pill warn">weak evidence · recovering</span>'
                else:
                    pills += '<span class="trace-pill good">evidence sufficient</span>'
                cards = "".join(
                    _doc_card(record, 220, decision=record.get("decision")) for record in graded
                )
                if not cards:
                    cards = '<div class="doc-item-snippet">No local passages were retrieved to grade.</div>'
                st.markdown(f'<div class="trace-summary">{pills}</div>{cards}', unsafe_allow_html=True)

        elif node == "transform_query":
            with st.expander("Query rewrite", expanded=False):
                st.markdown(
                    '<div class="query-box"><span class="label">Original question</span>'
                    f'{esc(step.get("original"))}</div>'
                    '<div class="query-arrow">↓</div>'
                    '<div class="query-box"><span class="label">Search-optimized question</span>'
                    f'{esc(step.get("rewritten"))}</div>',
                    unsafe_allow_html=True,
                )

        elif node == "web_search":
            docs = step.get("documents") or []
            with st.expander("Web search", expanded=False):
                pills = (
                    f'<span class="trace-pill accent">{len(docs)} web results</span>'
                    f'<span class="trace-pill">{esc(step.get("provider"))}</span>'
                )
                cards = "".join(_doc_card(doc, 300) for doc in docs)
                if not cards:
                    info = esc(step.get("error") or "No web results were returned.")
                    cards = f'<div class="doc-item-snippet">{info}</div>'
                st.markdown(f'<div class="trace-summary">{pills}</div>{cards}', unsafe_allow_html=True)

        elif node == "generate":
            with st.expander("Answer synthesis", expanded=False):
                mode_label = pipeline.MODE_LABELS.get(str(step.get("mode")), str(step.get("mode")))
                pills = (
                    f'<span class="trace-pill accent">{int(step.get("documents") or 0)} evidence passages</span>'
                    f'<span class="trace-pill">{esc(step.get("provider"))} · {esc(step.get("model"))}</span>'
                    f'<span class="trace-pill">{esc(mode_label)}</span>'
                )
                st.markdown(f'<div class="trace-summary">{pills}</div>', unsafe_allow_html=True)


def _mode_badge(mode: str) -> str:
    css = MODE_BADGE_CLASSES.get(mode, "grounded")
    label = pipeline.MODE_LABELS.get(mode, mode)
    return f'<span class="mode-badge {css}">{esc(label)}</span>'


def _render_entry(entry: dict[str, Any]) -> None:
    mode = str(entry.get("mode") or "local")
    with st.container(border=True):
        st.markdown(f'<div class="qa-question">{esc(entry.get("question"))}</div>', unsafe_allow_html=True)
        st.markdown(_mode_badge(mode), unsafe_allow_html=True)
        st.markdown(str(entry.get("answer") or ""))
        _render_sources(entry.get("sources") or [])
        for warning in entry.get("warnings") or []:
            st.caption(f"Note: {warning}")
        if entry.get("trace"):
            st.markdown('<div class="trace-heading">Workflow trace</div>', unsafe_allow_html=True)
            _render_trace(entry)


def _set_question(prompt: str) -> None:
    st.session_state["question_input"] = prompt


def _init_workspace_history(settings: Settings) -> None:
    if st.session_state.get("ask_workspace") != settings.workspace:
        st.session_state["ask_history"] = []
        st.session_state["ask_workspace"] = settings.workspace


def render_ask() -> None:
    # Reset the question box before the widget is created on the next run.
    if st.session_state.pop("_reset_question_input", False):
        st.session_state["question_input"] = ""

    render_page_head(
        "Ask your sources",
        "Ask Verity",
        "Ask a question. Verity retrieves evidence, grades every passage, rewrites weak queries, searches the web when needed, and cites its sources.",
    )
    settings = build_settings()
    _init_workspace_history(settings)

    try:
        engine = store.get_engine(settings.db_url)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Database connection failed: {exc}")
        return

    config_problems = settings.missing_settings(("llm", "embed"))
    if config_problems:
        st.warning("Finish setup first: " + " ".join(config_problems))
        if st.button("Open Settings", key="ask_open_settings", type="primary"):
            go("settings")
        return

    try:
        sources_list = store.list_sources(engine, settings.workspace)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read sources: {exc}")
        return

    stale = [
        item
        for item in sources_list
        if str(item.get("embedding_signature")) != settings.embedding_signature
    ]
    if stale:
        st.warning(
            f"{len(stale)} source(s) are indexed with another embedding model and will not be searched. Re-index them on the Sources page."
        )
        if st.button("Go to Sources", key="ask_go_sources_reindex"):
            go("sources")

    history = list(st.session_state.get("ask_history") or [])

    col_status, col_clear = st.columns([5.4, 1.1], vertical_alignment="center")
    with col_status:
        st.markdown(
            '<div class="status-row">'
            f'<span class="status-pill"><span class="dot"></span>{esc(settings.provider_label("llm"))} · {esc(settings.effective_model("llm"))}</span>'
            f'<span class="status-pill"><span class="dot"></span>{esc(settings.provider_label("embed"))} · {esc(settings.effective_model("embed"))}</span>'
            f'<span class="status-pill"><span class="dot"></span>Web search: {esc(settings.provider_label("search"))}</span>'
            f'<span class="status-pill"><span class="dot"></span>{len(sources_list)} source(s) in “{esc(settings.workspace)}”</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    with col_clear:
        if st.button(
            "Clear history",
            key="clear_ask_history",
            width="stretch",
            disabled=not bool(history),
        ):
            st.session_state["ask_history"] = []
            st.rerun()

    if not sources_list:
        st.info(
            "No sources are indexed yet. Verity will use web search fallback (or general knowledge) for your question. Add a URL or file on the Sources page for grounded local answers."
        )

    if history:
        for entry in history:
            _render_entry(entry)
    else:
        render_empty_card(
            "Ask a question that checks its own evidence",
            "Try a starter prompt or write your own question. Verity shows every step — retrieval, grading, rewrite, web search — and every source it used.",
        )

    with st.container(border=True):
        st.markdown("#### Ask a question")
        st.caption(
            "Verity grades every retrieved passage and searches the web only when local evidence falls short."
        )
        st.text_area(
            "Your question",
            key="question_input",
            placeholder="e.g. What are the key findings and limitations?",
            label_visibility="collapsed",
            height=90,
        )
        starter_cols = st.columns(3)
        for index, prompt in enumerate(STARTER_PROMPTS):
            with starter_cols[index]:
                st.button(
                    prompt,
                    key=f"starter_question_{index}",
                    width="stretch",
                    on_click=_set_question,
                    args=(prompt,),
                )
        ask_clicked = st.button("Ask Verity", key="ask_submit", type="primary", width="stretch")

    if not ask_clicked:
        return
    question = str(st.session_state.get("question_input") or "").strip()
    if not question:
        st.warning("Enter a question first.")
        return

    history_before = list(history)
    with st.container(border=True):
        st.markdown(f'<div class="qa-question">{esc(question)}</div>', unsafe_allow_html=True)
        status = st.status("Verity is checking its evidence…", expanded=True)
        mode_slot = st.empty()
        answer_slot = st.empty()
        answer_slot.markdown("_Starting the corrective loop…_")
        answer = ""
        final: dict[str, Any] | None = None
        try:
            for kind, payload in pipeline.run_corrective_rag(
                engine, settings.workspace, question, settings
            ):
                if kind == "status":
                    status.update(label=str(payload))
                elif kind == "token":
                    answer += str(payload)
                    answer_slot.markdown(f"{answer}▌")
                elif kind == "final":
                    final = payload
        except Exception as exc:  # noqa: BLE001
            final = {
                "answer": f"Workflow failed: {exc}",
                "sources": [],
                "trace": [],
                "mode": "error",
                "warnings": [str(exc)],
                "provider": settings.provider_label("llm"),
                "model": settings.effective_model("llm"),
                "search_provider": settings.provider_label("search"),
            }
        if final is None:
            final = {
                "answer": answer or "No answer was produced.",
                "sources": [],
                "trace": [],
                "mode": "error",
                "warnings": ["The workflow ended without a result."],
                "provider": settings.provider_label("llm"),
                "model": settings.effective_model("llm"),
                "search_provider": settings.provider_label("search"),
            }
        mode = str(final.get("mode") or "error")
        status.update(
            label=f"Corrective loop complete · {pipeline.MODE_LABELS.get(mode, mode)}",
            state="complete",
            expanded=False,
        )
        mode_slot.markdown(_mode_badge(mode), unsafe_allow_html=True)
        answer_slot.markdown(str(final.get("answer") or "_No answer produced._"))
        _render_sources(final.get("sources") or [])
        for warning in final.get("warnings") or []:
            st.caption(f"Note: {warning}")
        if final.get("trace"):
            st.markdown('<div class="trace-heading">Workflow trace</div>', unsafe_allow_html=True)
            _render_trace(final)

    entry = {
        "question": question,
        "answer": final.get("answer"),
        "sources": final.get("sources") or [],
        "trace": final.get("trace") or [],
        "mode": mode,
        "warnings": final.get("warnings") or [],
        "provider": final.get("provider") or settings.provider_label("llm"),
        "model": final.get("model") or settings.effective_model("llm"),
        "search_provider": final.get("search_provider") or settings.provider_label("search"),
    }
    st.session_state["ask_history"] = history_before + [entry]
    st.session_state["_reset_question_input"] = True
    st.rerun()
