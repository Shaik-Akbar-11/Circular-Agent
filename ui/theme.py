"""Clean, readable Light & Dark UI themes and HTML helpers for Circular Agent."""

from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

_LIGHT_VARS = """
    --bg: #F8FAFC;
    --surface: #FFFFFF;
    --surface-alt: #F1F5F9;
    --text: #0F172A;
    --text-muted: #475569;
    --border: #CBD5E1;
    --accent: #1D4ED8;
    --accent-text: #FFFFFF;
    --paper-bg: #FFFFFF;
    --paper-text: #0F172A;
    --paper-muted: #475569;
    --paper-border: #CBD5E1;
    --user-msg-bg: #EFF6FF;
    --agent-msg-bg: #FFFFFF;
    --badge-bg: #E2E8F0;
    --badge-text: #0F172A;
"""

_DARK_VARS = """
    --bg: #0F172A;
    --surface: #1E293B;
    --surface-alt: #0B1220;
    --text: #F8FAFC;
    --text-muted: #94A3B8;
    --border: #334155;
    --accent: #3B82F6;
    --accent-text: #FFFFFF;
    --paper-bg: #FFFDF9;
    --paper-text: #0F172A;
    --paper-muted: #475569;
    --paper-border: #CBD5E1;
    --user-msg-bg: #1E3A8A;
    --agent-msg-bg: #1E293B;
    --badge-bg: #334155;
    --badge-text: #F8FAFC;
"""


def build_theme_css(dark_mode: bool = False) -> str:
    """Return the complete CSS block for either Light or Dark theme."""
    theme_vars = _DARK_VARS if dark_mode else _LIGHT_VARS
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Merriweather:wght@400;700&display=swap');

:root {{
    {theme_vars}
    --radius: 10px;
    --navbar-h: 64px;
    --fs-body: 1rem;
    --font-ui: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-doc: 'Merriweather', Georgia, serif;
}}

/* Hide sidebar, Deploy button, and toolbar menu */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stToolbarActions"] {{
    display: none !important;
}}

/* Full-width canvas */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-ui);
    width: 100% !important;
    max-width: 100% !important;
}}

[data-testid="stMainBlockContainer"],
[data-testid="stAppViewBlockContainer"],
.main .block-container {{
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding-top: calc(var(--navbar-h) + 16px) !important;
    padding-left: 32px !important;
    padding-right: 32px !important;
    padding-bottom: 40px !important;
}}

h1, h2, h3, h4, h5, h6, p, li, label, input, textarea, select, button {{
    font-family: var(--font-ui);
}}

p, li {{
    color: var(--text);
    font-size: var(--fs-body);
    line-height: 1.55;
}}

h1 {{
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: var(--text) !important;
    margin: 0 0 4px 0 !important;
}}

h2, h3, h4 {{
    font-weight: 600 !important;
    color: var(--text) !important;
}}

/* Centered Top Navigation Bar */
header[data-testid="stHeader"] {{
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    height: var(--navbar-h) !important;
    min-height: var(--navbar-h) !important;
    background-color: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    z-index: 999 !important;
}}

[data-testid="stToolbar"] {{
    height: var(--navbar-h) !important;
    width: 100% !important;
    padding: 0 32px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    position: relative !important;
}}

[data-testid="stToolbar"] > div {{
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    position: relative !important;
}}

[data-testid="stHeaderLogoContainer"] {{
    position: absolute !important;
    left: 0 !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
}}

[data-testid="stTopNav"],
[data-testid="stTopNavSection"] {{
    margin: 0 auto !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 12px !important;
}}

[data-testid="stTopNavLink"] {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
    padding: 8px 18px !important;
    color: var(--text-muted) !important;
    border-radius: 8px !important;
    border-bottom: 2px solid transparent !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
}}

[data-testid="stTopNavLink"]:hover {{
    background-color: var(--surface-alt) !important;
    color: var(--text) !important;
}}

[data-testid="stTopNavLink"][aria-current="page"] {{
    color: var(--accent) !important;
    background-color: var(--surface-alt) !important;
    border-bottom: 2px solid var(--accent) !important;
}}

[data-testid="stTopNavLink"] > span:last-child,
[data-testid="stTopNavLink"] > span:last-child p {{
    font-weight: 600 !important;
    font-size: 0.98rem !important;
    color: inherit !important;
}}

/* Compact top status strip */
.ca-status-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 10px 16px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 16px;
}}

.ca-brand {{
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--text);
}}

.ca-chips {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}}

.ca-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background-color: var(--badge-bg);
    color: var(--badge-text);
    border: 1px solid var(--border);
}}

.ca-chip-accent {{
    background-color: var(--accent);
    color: var(--accent-text);
    border-color: var(--accent);
}}

.ca-subtitle {{
    color: var(--text-muted) !important;
    margin: 0 0 20px 0 !important;
    font-size: 0.98rem !important;
}}

/* Cards & Panels */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 16px !important;
}}

[data-testid="stMetric"] {{
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
}}

[data-testid="stMetricLabel"] p {{
    color: var(--text-muted) !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
}}

[data-testid="stMetricValue"] div {{
    color: var(--text) !important;
}}

/* Inputs */
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {{
    color: var(--text) !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
}}

[data-testid="stTextInput"] > div > div,
[data-testid="stTextArea"] > div > div,
[data-baseweb="base-input"],
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {{
    background-color: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-baseweb="base-input"] input,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] input {{
    background-color: transparent !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
    caret-color: var(--text) !important;
}}

[data-baseweb="select"] span:not([data-testid="stIconMaterial"]) {{
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
}}

[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] {{
    background-color: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}}

ul[role="listbox"] li {{
    color: var(--text) !important;
}}

/* Chat input & messages */
[data-testid="stChatInput"],
[data-testid="stBottom"] {{
    background-color: transparent !important;
}}

[data-testid="stChatInput"] > div {{
    background-color: var(--surface) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius) !important;
}}

[data-testid="stChatInput"] textarea {{
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
    caret-color: var(--text) !important;
}}

.ca-chat-msg {{
    padding: 12px 16px;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    margin-bottom: 10px;
}}

.ca-chat-user {{
    background-color: var(--user-msg-bg);
    border-left: 4px solid var(--accent);
}}

.ca-chat-assistant {{
    background-color: var(--agent-msg-bg);
}}

.ca-chat-role {{
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 4px;
}}

.ca-chat-body {{
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--text);
    line-height: 1.55;
}}

.ca-question-card {{
    background-color: var(--surface-alt);
    border: 1.5px solid var(--accent);
    border-radius: var(--radius);
    padding: 14px 16px;
    margin: 12px 0;
}}

.ca-question-kicker {{
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
}}

/* Circular Paper Document Preview */
.ca-paper-sheet {{
    background-color: var(--paper-bg);
    color: var(--paper-text);
    border: 1px solid var(--paper-border);
    border-radius: var(--radius);
    padding: 28px 32px;
    margin-bottom: 16px;
    font-family: var(--font-doc);
}}

.ca-paper-sheet * {{
    color: var(--paper-text);
    font-family: var(--font-doc);
}}

.ca-paper-heading {{
    text-align: center;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding-bottom: 10px;
    border-bottom: 1.5px solid var(--paper-text);
    margin-bottom: 12px;
}}

.ca-paper-date {{
    text-align: right;
    font-size: 0.9rem;
    color: var(--paper-muted);
    margin-bottom: 10px;
}}

.ca-paper-subject {{
    font-weight: 700;
    font-size: 1.1rem;
    margin-bottom: 14px;
}}

.ca-paper-body {{
    font-size: 0.98rem;
    line-height: 1.65;
    white-space: pre-wrap;
    word-break: break-word;
}}

/* Buttons */
button[kind="primary"], [data-testid="stBaseButton-primary"] {{
    background-color: var(--accent) !important;
    color: var(--accent-text) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}}

button[kind="primary"] p, [data-testid="stBaseButton-primary"] p {{
    color: var(--accent-text) !important;
}}

button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button[kind="secondary"],
[data-testid="stFormSubmitButton"] button {{
    background-color: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}}

button[kind="secondary"] p,
[data-testid="stBaseButton-secondary"] p,
[data-testid="stFormSubmitButton"] button p {{
    color: var(--text) !important;
}}

/* Banners */
.ca-banner {{
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 12px 16px;
    border-radius: var(--radius);
    background-color: var(--surface-alt);
    color: var(--text);
    border: 1px solid var(--border);
    margin: 10px 0;
}}

.ca-banner-error {{
    border-style: dashed;
    border-width: 1.5px;
}}

.ca-banner-warning {{
    border-width: 2px;
}}

.ca-banner-title {{
    font-weight: 700;
    margin-right: 6px;
}}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--surface-alt) !important;
    color: var(--text) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: var(--radius) !important;
}}

[data-testid="stFileUploaderDropzone"] * {{
    color: var(--text) !important;
}}

/* Expander & Status */
[data-testid="stExpander"], [data-testid="stStatusWidget"] {{
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stStatusWidget"] p {{
    color: var(--text) !important;
}}

@media (max-width: 768px) {{
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewBlockContainer"],
    .main .block-container {{
        padding-left: 16px !important;
        padding-right: 16px !important;
    }}
    [data-testid="stHeaderLogoContainer"] {{
        display: none !important;
    }}
    [data-testid="stTopNavLink"]:has([data-testid="stIconMaterial"]) > span:last-child {{
        display: none !important;
    }}
    .ca-paper-sheet {{
        padding: 18px;
    }}
}}

/* Icon-font protection rule — MUST remain AFTER all font rules */
[data-testid="stIconMaterial"],
.material-symbols-rounded,
span[class*="material-symbols"] {{
    font-family: "Material Symbols Rounded" !important;
    font-feature-settings: "liga" !important;
    text-transform: none !important;
    letter-spacing: normal !important;
    font-variant: normal !important;
}}
</style>
"""


def inject_theme(dark_mode: bool = False) -> None:
    """Inject Light or Dark stylesheet."""
    st.markdown(build_theme_css(dark_mode=dark_mode), unsafe_allow_html=True)


def status_chip(label: str, *, accent: bool = False) -> str:
    """Return escaped HTML for a status pill."""
    cls = "ca-chip ca-chip-accent" if accent else "ca-chip"
    return f'<span class="{cls}">{html.escape(label)}</span>'


def render_top_status_bar(*, test_mode: bool, sender_address: str, dark_mode: bool) -> tuple[bool, bool]:
    """Render top status bar with theme toggle and New Circular button.

    Returns:
        (new_dark_mode, new_circular_clicked)
    """
    mode_chip = (
        status_chip("Test Mode (Sender Only)")
        if test_mode
        else status_chip("Live Send Mode", accent=True)
    )
    sender_chip = status_chip(sender_address)

    bar_col, theme_col, new_col = st.columns([4, 1, 1], vertical_alignment="center")
    with bar_col:
        st.markdown(
            f"""
            <div class="ca-status-bar">
                <span class="ca-brand">Circular Agent</span>
                <div class="ca-chips">
                    {mode_chip}
                    {sender_chip}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with theme_col:
        toggled_dark = st.toggle(
            "Dark theme",
            key="ui_dark_mode_toggle",
        )
    with new_col:
        new_clicked = st.button(
            "New circular",
            key="nav_new_circular_btn",
            use_container_width=True,
        )
    return toggled_dark, new_clicked


def render_page_header(title: str, subtitle: str) -> None:
    """Render page heading and one-line subtitle."""
    st.markdown(
        f'<h1>{html.escape(title)}</h1>'
        f'<p class="ca-subtitle">{html.escape(subtitle)}</p>',
        unsafe_allow_html=True,
    )


def render_paper_preview(subject: str, body: str, date_str: str | None = None) -> None:
    """Render circular preview as a formatted paper document."""
    display_date = date_str or datetime.now().strftime("%B %d, %Y")
    safe_subject = html.escape(subject.strip()) if subject.strip() else "Untitled Circular"
    safe_body = (
        html.escape(body.strip())
        if body.strip()
        else "Your generated circular will appear here as soon as the agent drafts it."
    )
    st.markdown(
        f"""
        <div class="ca-paper-sheet">
            <div class="ca-paper-heading">CIRCULAR</div>
            <div class="ca-paper-date">Date: {html.escape(display_date)}</div>
            <div class="ca-paper-subject">Subject: {safe_subject}</div>
            <div class="ca-paper-body">{safe_body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(kind: str, title: str, message: str) -> None:
    """Render an accessible status banner."""
    icons = {"success": "✓", "error": "✕", "warning": "⚠", "info": "ⓘ"}
    safe_kind = kind if kind in icons else "info"
    st.markdown(
        f"""
        <div class="ca-banner ca-banner-{safe_kind}" role="status">
            <span aria-hidden="true">{icons[safe_kind]}</span>
            <div>
                <span class="ca-banner-title">{html.escape(title)}</span>
                <span>{html.escape(message)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_question_card(question: str) -> None:
    """Render an inline agent question card."""
    st.markdown(
        f"""
        <div class="ca-question-card">
            <div class="ca-question-kicker">Agent Question</div>
            <div>{html.escape(question)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chat_message(role: str, content: str) -> None:
    """Render one chat message with escaped plain text."""
    is_user = role == "user"
    cls = "ca-chat-msg ca-chat-user" if is_user else "ca-chat-msg ca-chat-assistant"
    label = "You" if is_user else "Circular Agent"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="ca-chat-role">{label}</div>
            <div class="ca-chat-body">{html.escape(content)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
