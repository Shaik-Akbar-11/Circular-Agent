"""Circular Agent — Streamlit web application entrypoint."""

from __future__ import annotations

import logging

import streamlit as st

from config import ConfigError, load_config
from db import init_db
from ui.theme import inject_theme, render_banner
from ui.views import init_or_restore_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    st.set_page_config(
        page_title="Circular Agent",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    dark_mode = bool(st.session_state.get("dark_mode", False))
    st.session_state["_injected_dark_mode"] = dark_mode
    inject_theme(dark_mode=dark_mode)

    try:
        config = load_config()
    except ConfigError as exc:
        render_banner(
            "error",
            "Configuration Error",
            f"Fix your .env file and restart the app. Details: {exc}",
        )
        st.stop()
        return

    init_db(config.db_path)
    init_or_restore_session(config)
    st.session_state["_app_config"] = config

    pages = [
        st.Page(
            "pages/dashboard_page.py",
            title="Dashboard",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page(
            "pages/agent_page.py",
            title="Agent",
            icon=":material/edit_note:",
        ),
        st.Page(
            "pages/history_page.py",
            title="History",
            icon=":material/history:",
        ),
    ]
    pg = st.navigation(pages, position="top")
    pg.run()


if __name__ == "__main__":
    main()
