"""History page entrypoint for st.navigation."""

from __future__ import annotations

import streamlit as st

from ui.views import render_history_page

config = st.session_state.get("_app_config")
if config is not None:
    render_history_page(config)

