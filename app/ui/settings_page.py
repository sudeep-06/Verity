"""Settings page: providers, API keys, models, web search and storage."""

from __future__ import annotations

import streamlit as st

from app import providers, store
from app.settings import Settings
from .common import (
    ROLE_DEFAULT_PROVIDER,
    ROLE_PRESETS,
    build_settings,
    on_provider_change,
    render_page_head,
    set_flash,
)

ROLE_DESCRIPTIONS = {
    "llm": "The model that grades passages, rewrites weak queries and writes your answers. Use any OpenAI-compatible provider, Anthropic Claude, or a local Ollama model.",
    "embed": "Turns source chunks and questions into vectors for retrieval. Use a hosted provider or the built-in offline embedder.",
    "search": "Used only when local evidence is graded weak. OpenRouter Web Search uses the web plugin; Tavily works with an API key or keyless; DuckDuckGo needs no key but is best effort.",
}

ROLE_PLACEHOLDERS = {
    "llm": "e.g. openai/gpt-6.2-sol, claude-sonnet-5-6, gemini-3.8-flash",
    "embed": "e.g. text-embedding-3-small, gemini-embedding-001",
    "search": "e.g. openai/gpt-6.2-sol",
}


def _model_options(role: str, provider: str) -> list[str]:
    preset = ROLE_PRESETS[role][provider]
    cached = st.session_state.get("fetched_models", {}).get(f"{role}:{provider}", [])
    current = str(
        st.session_state.get(f"{role}_model") or preset.get("default_model") or ""
    )
    options: list[str] = []
    for item in [current, *preset.get("models", []), *cached]:
        item = str(item)
        if item and item not in options:
            options.append(item)
    return options


def _needs_model(role: str, provider: str) -> bool:
    return bool(ROLE_PRESETS[role][provider].get("requires_model", True))


def _needs_base_url(role: str, provider: str) -> bool:
    if role == "search":
        return False
    return provider in ("custom", "ollama")


def _active_key_providers() -> list[str]:
    active: list[str] = []
    for role in ("llm", "embed", "search"):
        provider = str(
            st.session_state.get(f"{role}_provider") or ROLE_DEFAULT_PROVIDER[role]
        )
        preset = ROLE_PRESETS.get(role, {}).get(provider, {})
        if preset.get("requires_key") and provider not in active:
            active.append(provider)
    return active


def _render_keys_section() -> None:
    active = _active_key_providers()
    with st.container(border=True):
        st.markdown("#### API keys")
        if not active:
            st.caption(
                "No API keys are required for the current setup. The offline embedder and keyless web search need no key."
            )
            return
        st.caption(
            "Keys stay in this browser session only. On Streamlit Cloud, add them in App settings → Secrets so they load automatically. One OpenRouter key works for the answer model, embeddings and web search."
        )
        cols = st.columns(min(2, len(active))) if len(active) > 1 else [st.container()]
        for index, provider in enumerate(active):
            preset = next(
                (
                    ROLE_PRESETS[role][provider]
                    for role in ("llm", "embed", "search")
                    if provider in ROLE_PRESETS[role]
                ),
                {},
            )
            label = str(preset.get("label", provider))
            col = cols[index % len(cols)]
            with col:
                st.text_input(
                    f"{label} API key",
                    key=f"key_{provider}",
                    type="password",
                    placeholder="Paste your key",
                    help=f"Used for the {label} provider in your current setup.",
                )


def _test_llm(settings: Settings) -> str:
    text = providers.complete_chat(
        settings,
        [{"role": "user", "content": "Reply with the single word: OK."}],
        system="You are a connection test. Reply with OK.",
        max_tokens=64,
    )
    return (text.strip() or "OK")[:80]


def _test_embedding(settings: Settings) -> int:
    vectors = providers.embed_texts(settings, ["connection test"])
    if not vectors or not vectors[0]:
        raise providers.ProviderError("The provider returned an empty embedding.")
    return len(vectors[0])


def _test_search(settings: Settings) -> list[dict]:
    return providers.web_search(settings, "corrective RAG self-RAG", max_results=2)


def _render_search_fields(settings: Settings, provider: str, preset: dict) -> None:
    if provider == "openrouter":
        if _needs_model("search", provider):
            options = _model_options("search", provider)
            current = str(st.session_state.get("search_model") or (options[0] if options else ""))
            st.selectbox(
                "Search model",
                options=options,
                index=options.index(current) if current in options else 0,
                key="search_model",
                accept_new_options=True,
                placeholder=ROLE_PLACEHOLDERS["search"],
                help="The OpenRouter model that runs the web search plugin. Pick one or type any model ID, then press Enter.",
            )
        col_test, col_fetch, _ = st.columns([1.1, 1.4, 1.6], vertical_alignment="center")
        with col_test:
            if st.button("Test web search", key="search_test", width="stretch"):
                draft = build_settings()
                with st.spinner("Running a test web search…"):
                    try:
                        results = _test_search(draft)
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))
                    else:
                        if results:
                            top = results[0].get("title") or results[0].get("source")
                            st.success(f"Web search works. {len(results)} result(s). Top: {top}")
                        else:
                            st.warning("Web search returned no results.")
        with col_fetch:
            if st.button("Load models", key="search_fetch", width="stretch"):
                draft = build_settings()
                try:
                    models = providers.fetch_models(draft, "search")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    cache = dict(st.session_state.get("fetched_models") or {})
                    cache[f"search:{provider}"] = models
                    st.session_state["fetched_models"] = cache
                    set_flash(f"Loaded {len(models)} models for {preset.get('label', provider)}.")
                    st.rerun()
    elif provider == "tavily":
        st.text_input(
            "Tavily API key (optional)",
            key="key_tavily",
            type="password",
            placeholder="tvly-... — leave empty for keyless mode",
            help="Leave empty to use Tavily's keyless mode (free, rate-limited). Add a key for higher limits.",
        )
        st.caption("Tavily keyless mode works without an account but is rate-limited. Add an API key for reliable search.")
        if st.button("Test web search", key="search_test", width="stretch"):
            draft = build_settings()
            with st.spinner("Running a test web search…"):
                try:
                    results = _test_search(draft)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    if results:
                        top = results[0].get("title") or results[0].get("source")
                        st.success(f"Web search works. {len(results)} result(s). Top: {top}")
                    else:
                        st.warning("Web search returned no results.")
    elif provider == "duckduckgo":
        st.caption(
            "DuckDuckGo needs no API key. It is fetched from DuckDuckGo's lightweight HTML pages and can be rate-limited for automated requests."
        )
        if st.button("Test web search", key="search_test", width="stretch"):
            draft = build_settings()
            with st.spinner("Running a test web search…"):
                try:
                    results = _test_search(draft)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    if results:
                        top = results[0].get("title") or results[0].get("source")
                        st.success(f"Web search works. {len(results)} result(s). Top: {top}")
                    else:
                        st.warning("Web search returned no results.")
    else:
        st.caption(
            "Web search is off. When local evidence is graded weak, Verity answers from the best local passages or general knowledge and labels it clearly."
        )


def _render_provider_and_model(role: str, settings: Settings) -> None:
    provider_ids = list(ROLE_PRESETS[role].keys())
    provider = str(
        st.session_state.get(f"{role}_provider") or ROLE_DEFAULT_PROVIDER[role]
    )
    if provider not in provider_ids:
        provider = ROLE_DEFAULT_PROVIDER[role]
    preset = ROLE_PRESETS[role][provider]

    st.caption(ROLE_DESCRIPTIONS[role])

    if role == "search":
        st.selectbox(
            "Web search provider",
            options=provider_ids,
            index=provider_ids.index(provider),
            format_func=lambda pid: str(ROLE_PRESETS[role][pid].get("label", pid)),
            key="search_provider",
            on_change=on_provider_change,
            args=(role,),
            help="Pick the recovery search provider. You can change it at any time.",
        )
        _render_search_fields(settings, provider, preset)
        return

    col_provider, col_model = st.columns([1, 1.35], vertical_alignment="top")
    with col_provider:
        st.selectbox(
            "Provider",
            options=provider_ids,
            index=provider_ids.index(provider),
            format_func=lambda pid: str(ROLE_PRESETS[role][pid].get("label", pid)),
            key=f"{role}_provider",
            on_change=on_provider_change,
            args=(role,),
            help="Pick any provider. You can change it at any time.",
        )
    with col_model:
        if _needs_model(role, provider):
            options = _model_options(role, provider)
            current = str(st.session_state.get(f"{role}_model") or (options[0] if options else ""))
            if options and provider != "custom":
                st.selectbox(
                    "Model",
                    options=options,
                    index=options.index(current) if current in options else 0,
                    key=f"{role}_model",
                    accept_new_options=True,
                    placeholder=ROLE_PLACEHOLDERS[role],
                    help="Pick a common model or type any model ID, then press Enter.",
                )
            else:
                st.text_input(
                    "Model",
                    key=f"{role}_model",
                    placeholder=ROLE_PLACEHOLDERS[role],
                    help="Enter the exact model ID expected by this provider.",
                )
        else:
            st.caption("Built-in offline embedder: no model choice and no API key needed.")

    if _needs_base_url(role, provider):
        st.text_input(
            "Base URL",
            key=f"{role}_base_url",
            placeholder="https://your-endpoint/v1",
            help="OpenAI-compatible base URL. For Ollama the default is http://localhost:11434/v1.",
        )

    preset_label = str(preset.get("label", provider))
    is_fixed = not _needs_model(role, provider)
    if not is_fixed:
        col_test, col_fetch, _ = st.columns([1.1, 1.4, 1.6], vertical_alignment="center")
        with col_test:
            if st.button("Test connection", key=f"{role}_test", width="stretch"):
                draft = build_settings()
                with st.spinner(f"Testing {preset_label}…"):
                    try:
                        if role == "llm":
                            reply = _test_llm(draft)
                            st.success(f"Connected. Model replied: {reply}")
                        else:
                            dims = _test_embedding(draft)
                            st.success(f"Connected. Embeddings have {dims} dimensions.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))
        with col_fetch:
            if st.button("Load models", key=f"{role}_fetch", width="stretch"):
                draft = build_settings()
                try:
                    models = providers.fetch_models(draft, role)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    cache = dict(st.session_state.get("fetched_models") or {})
                    cache[f"{role}:{provider}"] = models
                    st.session_state["fetched_models"] = cache
                    set_flash(f"Loaded {len(models)} models for {preset_label}.")
                    st.rerun()
    elif role == "embed":
        st.caption(
            "Offline hashing embedder with 768 dimensions. Good for small demos and offline use; use a hosted model for stronger semantic retrieval."
        )

    if role == "embed":
        st.info(
            "Changing the embedding model changes the vector space. Re-index your sources on the Sources page after choosing it."
        )
    if role == "llm" and provider == "anthropic":
        st.caption(
            "Claude uses the native Anthropic API. The model list comes from your account when you click Load models."
        )
    if provider in ("custom", "ollama"):
        st.caption("API key is optional for this provider.")


def _render_storage(settings: Settings) -> None:
    st.caption(
        "Sources and chunk embeddings are stored here. SQLite works out of the box; PostgreSQL (for example Neon or Supabase) keeps data across deployments."
    )
    col_url, col_ws = st.columns([2, 1])
    with col_url:
        st.text_input(
            "Database URL",
            key="db_url",
            placeholder="sqlite:///data/verity.sqlite",
            help="SQLite or PostgreSQL connection URL. For example: postgresql://user:password@host/db?sslmode=require",
        )
    with col_ws:
        st.text_input(
            "Workspace",
            key="workspace",
            placeholder="default",
            help="Sources are grouped by workspace name. Use the same name to return to them later.",
        )
    if st.button("Test database connection", key="db_test"):
        draft = build_settings()
        try:
            engine = store.get_engine(draft.db_url)
            items = store.list_sources(engine, draft.workspace)
            st.success(
                f"Connected. {len(items)} source(s) in workspace '{draft.workspace}'."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Database connection failed: {exc}")
    st.caption(
        "Tip: use a PostgreSQL URL to keep your knowledge base when the app restarts. Never commit database credentials."
    )


def render_settings() -> None:
    render_page_head(
        "Setup",
        "Providers & settings",
        "Bring your own provider for answers, embeddings and web search. Mix them freely — nothing is locked to a single vendor.",
    )
    settings = build_settings()
    problems = settings.missing_settings()
    if problems:
        st.warning("Some settings are still missing: " + " ".join(problems))
    else:
        st.success(
            f"Ready. Answers: {settings.provider_label('llm')} · Embeddings: {settings.provider_label('embed')} · Web search: {settings.provider_label('search')}"
        )

    _render_keys_section()
    st.write("")

    tabs = st.tabs(["Answer model", "Embeddings", "Web search", "Storage & workspace"])
    with tabs[0]:
        _render_provider_and_model("llm", settings)
    with tabs[1]:
        _render_provider_and_model("embed", settings)
    with tabs[2]:
        _render_provider_and_model("search", settings)
    with tabs[3]:
        _render_storage(settings)

    st.caption(
        "Settings apply immediately and stay for this browser session. On Streamlit Cloud, put API keys and DATABASE_URL in app Secrets."
    )
