"""Verity — Corrective RAG agent (Streamlit entry point).

Run locally:      streamlit run corrective_rag.py
Streamlit Cloud:  set the main file path to corrective_rag.py
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from app.ui.ask_page import render_ask  # noqa: E402
from app.ui.common import (  # noqa: E402
    init_state,
    inject_theme,
    render_nav,
    show_flash,
)
from app.ui.landing import render_landing  # noqa: E402
from app.ui.settings_page import render_settings  # noqa: E402
from app.ui.sources_page import render_sources  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="Verity · Corrective RAG Agent",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()
    init_state()

    page = str(st.session_state.get("page") or "home")
    if page not in ("home", "sources", "ask", "settings"):
        page = "home"

    render_nav(page)
    show_flash()

    if page == "sources":
        render_sources()
    elif page == "ask":
        render_ask()
    elif page == "settings":
        render_settings()
    else:
        render_landing()


if __name__ == "__main__":
    main()
