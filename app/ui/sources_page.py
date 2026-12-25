"""Sources page: index URLs and uploads, list, re-index and delete sources."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from app import ingest, providers, store
from app.settings import Settings
from .common import build_settings, esc, go, render_empty_card, render_page_head, set_flash

KIND_LABELS = {"web": "Web page", "pdf": "PDF", "file": "Text file"}


def _format_created(value: Any) -> str:
    if isinstance(value, datetime):
        return value.strftime("%b %d, %Y")
    return str(value or "")


def _engine_or_error(settings: Settings):
    try:
        return store.get_engine(settings.db_url)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Database connection failed: {exc}")
        return None


def _render_stats(settings: Settings, sources_list: list[dict[str, Any]]) -> None:
    total_chunks = sum(int(item.get("chunk_count") or 0) for item in sources_list)
    search_label = settings.provider_label("search")
    search_sub = settings.effective_search_model() if settings.provider_id("search") == "openrouter" else "used only when evidence is weak"
    st.markdown(
        f"""
<div class="stat-grid">
  <div class="stat-card"><div class="stat-label">Sources</div><div class="stat-value">{len(sources_list)}</div><div class="stat-sub">in workspace “{esc(settings.workspace)}”</div></div>
  <div class="stat-card"><div class="stat-label">Searchable chunks</div><div class="stat-value">{total_chunks}</div><div class="stat-sub">each with a vector embedding</div></div>
  <div class="stat-card"><div class="stat-label">Embedding model</div><div class="stat-value" style="font-size:1.05rem">{esc(settings.effective_embed_model())}</div><div class="stat-sub">{esc(settings.provider_label("embed"))}</div></div>
  <div class="stat-card"><div class="stat-label">Web fallback</div><div class="stat-value" style="font-size:1.05rem">{esc(search_label)}</div><div class="stat-sub">{esc(search_sub)}</div></div>
</div>
""",
        unsafe_allow_html=True,
    )


def _index_document(settings: Settings, engine, document: ingest.LoadedDocument) -> None:
    chunks = ingest.chunk_document(document)
    if not chunks:
        raise ingest.IngestError("No text chunks could be created from this source.")
    vectors = providers.embed_texts(settings, [chunk.text for chunk in chunks])
    if not vectors or not vectors[0]:
        raise ingest.IngestError("The embedding provider returned no vectors.")
    source_id = store.add_source(
        engine,
        workspace=settings.workspace,
        title=document.title,
        source=document.source,
        kind=document.kind,
        chunks_list=chunks,
        vectors=vectors,
        signature=settings.embedding_signature,
        replace=True,
    )
    set_flash(
        f"Indexed “{document.title}” (source {source_id}): {len(chunks)} chunks · "
        f"{len(vectors[0])} dimensions · {settings.provider_label('embed')}.",
        "success",
    )


def _reindex_sources(settings: Settings, engine, stale: list[dict[str, Any]]) -> None:
    progress = st.progress(0.0, text="Re-indexing…")
    status = st.empty()
    failures: list[str] = []
    done = 0
    total = max(1, len(stale))
    for item in stale:
        source_id = int(item["id"])
        title = str(item.get("title") or "Source")
        status.info(f"Re-indexing {title} with {settings.effective_embed_model()}…")
        try:
            rows = store.source_chunks(engine, settings.workspace, source_id)
            if not rows:
                continue
            vectors = providers.embed_texts(settings, [str(row["text"]) for row in rows])
            store.update_source_embeddings(
                engine, settings.workspace, source_id, vectors, settings.embedding_signature
            )
            done += 1
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{title}: {exc}")
        progress.progress((done + len(failures)) / total, text=f"Re-indexed {done} of {len(stale)}")
    progress.empty()
    status.empty()
    if done:
        set_flash(
            f"Re-indexed {done} source(s) with {settings.effective_embed_model()}.", "success"
        )
    if failures:
        set_flash("Re-index failed for: " + " | ".join(failures), "error" if not done else "warning")


def render_sources() -> None:
    render_page_head(
        "Knowledge base",
        "Your sources",
        "Index a web URL or upload PDF, TXT or Markdown files. Verity retrieves from these sources and falls back to web search only when local evidence is weak.",
    )
    settings = build_settings()
    engine = _engine_or_error(settings)
    if engine is None:
        return

    embed_problems = settings.missing_settings(("embed",))
    if embed_problems:
        st.warning("The embedding model is not ready: " + " ".join(embed_problems))
        if st.button("Open Settings", key="sources_open_settings", type="primary"):
            go("settings")
        _render_stats(settings, [])
        return

    try:
        sources_list = store.list_sources(engine, settings.workspace)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read sources: {exc}")
        return

    _render_stats(settings, sources_list)

    # --- Add a source --------------------------------------------------------
    with st.container(border=True):
        st.markdown("#### Add a source")
        st.caption(
            "Text is extracted, split into overlapping chunks, embedded with the current embedding model, and stored in your knowledge base."
        )
        mode = st.radio(
            "Source type",
            ["URL", "File upload"],
            horizontal=True,
            key="source_input_mode",
            label_visibility="collapsed",
        )
        if mode == "URL":
            url = st.text_input(
                "Document URL",
                key="doc_url",
                placeholder="https://arxiv.org/pdf/2307.09288.pdf",
                help="Paste an http(s) URL. PDF links and web pages are supported.",
            ).strip()
            if st.button("Index URL", key="index_url_button", type="primary"):
                if not url:
                    set_flash("Enter a URL first.", "warning")
                    st.rerun()
                with st.spinner(f"Downloading and indexing {url}…"):
                    try:
                        document = ingest.load_url(url)
                        _index_document(settings, engine, document)
                    except Exception as exc:  # noqa: BLE001
                        set_flash(f"Indexing failed: {exc}", "error")
                st.rerun()
        else:
            uploaded = st.file_uploader(
                "Upload a document",
                type=["pdf", "txt", "md"],
                key=f"doc_uploader_{st.session_state.uploader_nonce}",
                label_visibility="collapsed",
            )
            if uploaded is not None:
                st.caption(f"{uploaded.name} · {len(uploaded.getvalue()) / 1024:.0f} KB")
                if st.button("Index file", key="index_file_button", type="primary"):
                    with st.spinner(f"Indexing {uploaded.name}…"):
                        try:
                            document = ingest.load_uploaded(uploaded.name, uploaded.getvalue())
                            _index_document(settings, engine, document)
                        except Exception as exc:  # noqa: BLE001
                            set_flash(f"Indexing failed: {exc}", "error")
                    st.session_state.uploader_nonce = int(
                        st.session_state.get("uploader_nonce", 0)
                    ) + 1
                    st.rerun()
            st.caption(
                f"Using {settings.provider_label('embed')} · {settings.effective_embed_model()}"
            )

    # --- Re-index banner -------------------------------------------------------
    stale = store.sources_needing_reindex(engine, settings.workspace, settings.embedding_signature)
    if stale:
        with st.container(border=True):
            st.markdown("#### Re-index needed")
            st.warning(
                f"{len(stale)} source(s) were indexed with another embedding model and are not searched right now. Re-index them with {settings.effective_embed_model()} ({settings.provider_label('embed')})."
            )
            if st.button("Re-index sources", key="reindex_button", type="primary"):
                _reindex_sources(settings, engine, stale)
                st.rerun()

    # --- Source list -----------------------------------------------------------
    if not sources_list:
        render_empty_card(
            "No sources yet",
            "Add a URL or upload a PDF, TXT or Markdown file above. Then open Ask to test the corrective loop with grounded, cited answers.",
        )
        st.stop()
        return

    st.markdown("#### In this workspace")
    for item in sources_list:
        source_id = int(item["id"])
        is_stale = str(item.get("embedding_signature")) != settings.embedding_signature
        kind_label = KIND_LABELS.get(str(item.get("kind")), "Source")
        meta = (
            f"{kind_label} · {int(item.get('chunk_count') or 0)} chunks · "
            f"indexed {_format_created(item.get('created_at'))} · {item.get('embedding_signature')}"
        )
        with st.container(border=True):
            cols = st.columns([5.2, 1.5, 0.9], vertical_alignment="center")
            with cols[0]:
                st.markdown(
                    f'<div class="doc-name">{esc(item.get("title"))}</div>'
                    f'<div class="doc-meta">{esc(meta)}</div>'
                    f'<div class="doc-meta">{esc(item.get("source"))}</div>',
                    unsafe_allow_html=True,
                )
            with cols[1]:
                if is_stale:
                    st.markdown(
                        '<span class="badge warn">Needs re-index</span>', unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<span class="badge ok">Indexed</span>', unsafe_allow_html=True
                    )
            with cols[2]:
                if st.button("Delete", key=f"delete_source_{source_id}", width="stretch"):
                    store.delete_source(engine, settings.workspace, source_id)
                    set_flash(f"Deleted {item.get('title')}.", "info")
                    st.rerun()

    col_a, col_b, _ = st.columns([1.15, 1.15, 3.4], vertical_alignment="center")
    with col_a:
        if st.button("Open Ask", key="sources_open_ask", type="primary", width="stretch"):
            go("ask")
    with col_b:
        with st.popover("Delete all", width="stretch"):
            st.write(
                f"This deletes every source and chunk in workspace “{settings.workspace}”. This cannot be undone."
            )
            if st.button("Confirm delete all", key="confirm_delete_all", type="primary"):
                removed = store.delete_all_sources(engine, settings.workspace)
                set_flash(f"Deleted {removed} source(s).", "info")
                st.rerun()
