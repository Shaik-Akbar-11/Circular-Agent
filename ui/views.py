"""Dashboard, Agent, and History views for Circular Agent."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from agent import (
    AgentAPIError,
    AgentState,
    AgentTurnResult,
    deserialize_contents,
    resume_agent_with_user_answer,
    run_agent_turn,
    serialize_contents,
)
from circular_pdf import (
    CircularData,
    check_pdf_assets,
    compose_circular_email_body,
    load_circular_defaults,
    normalize_encl,
    render_circular_pdf_bytes,
    render_pdf_pages_as_images,
    sanitize_filename,
)
from config import AppConfig
from db import (
    clear_session_state,
    get_send_history,
    get_send_recipients_log,
    get_sent_count_last_24h,
    load_session_state,
    peek_default_ref_no,
    save_session_state,
)
from emailer import ApprovalRequiredError, SendReport, create_approval_token, send_circular
from ui.theme import (
    inject_theme,
    render_banner,
    render_chat_message,
    render_page_header,
    render_question_card,
    render_top_status_bar,
    status_chip,
)
from uploads import (
    ALLOWED_MAIL_EXTENSIONS,
    ParsedMailsFile,
    UploadedPdfInfo,
    extract_dept_year_mentions,
    filter_recipients,
    format_addressee_from_selection,
    parse_mails_upload,
    resolve_checklist_selection,
    validate_uploaded_pdf,
)

logger = logging.getLogger(__name__)

DAILY_RECIPIENT_LIMIT = 300
DAILY_WARNING_THRESHOLD = 250
DASHBOARD_PAGE_SIZE = 10
DEFAULT_PDF_MESSAGE = "Please find the attached circular."
_UPLOADED_MAILS_HELP = (
    "10 MB per file • Supported: xlsx, xls, csv, tsv, txt, json, docx, pdf (text-based)"
)


def _dedupe_display_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Collapse accidental consecutive duplicate messages on session restore."""
    deduped: list[dict[str, str]] = []
    for item in messages:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if not role or not content:
            continue
        if deduped and deduped[-1]["role"] == role and deduped[-1]["content"] == content:
            continue
        deduped.append({"role": role, "content": content})
    return deduped


def persist_current_session(db_path: Path | str) -> None:
    """Save active agent and draft state to SQLite (never saves uploaded emails)."""
    state: AgentState = st.session_state["agent_state"]
    test_mode = st.session_state.get(
        "dash_test_mode_checkbox",
        st.session_state.get("_saved_test_mode", True),
    )
    st.session_state["_saved_test_mode"] = bool(test_mode)

    draft_details = state.draft_snapshot()
    draft_details["missing_details"] = list(state.draft_missing_details)
    draft_details["draft_ref_cleared"] = bool(state.draft_ref_cleared)
    draft_details["user_edited_ref_no"] = bool(state.user_edited_ref_no)
    draft_details["user_edited_signatory"] = bool(state.user_edited_signatory)
    draft_details["user_edited_copy_to"] = bool(state.user_edited_copy_to)
    draft_details["user_edited_addressee"] = bool(state.user_edited_addressee)

    save_session_state(
        db_path,
        {
            "messages": serialize_contents(state.contents),
            "display_messages": st.session_state.get("display_messages", []),
            "draft_subject": state.draft_subject,
            "draft_body": state.draft_body,
            "draft_details": draft_details,
            "selected_groups": [],
            "extra_recipients_text": "",
            "pending_question": state.pending_question,
            "pending_tool_state": state.pending_tool_state,
            "pending_send_ready": state.pending_send_ready,
            "test_mode": bool(test_mode),
        },
    )


def init_or_restore_session(config: AppConfig) -> None:
    """Initialize Streamlit session_state from SQLite on fresh load/refresh."""
    if st.session_state.get("_session_initialized"):
        return

    saved = load_session_state(config.db_path)
    truly_restored = False
    default_sig, default_copy = load_circular_defaults()
    today_str = datetime.now().strftime("%d.%m.%Y")
    proposed_ref = (
        peek_default_ref_no(config.db_path, config.ref_prefix)
        if config.ref_prefix
        else ""
    )

    if saved:
        contents = deserialize_contents(saved.get("messages", []))
        draft_subject = saved.get("draft_subject", "")
        draft_body = saved.get("draft_body", "")
        details = saved.get("draft_details") or {}
        structured = CircularData.from_dict(
            details,
            fallback_subject=draft_subject,
            fallback_body=draft_body,
        )
        if not structured.issue_date:
            structured.issue_date = today_str

        user_edited_ref = bool(details.get("user_edited_ref_no", False))
        user_edited_sig = bool(details.get("user_edited_signatory", False))
        user_edited_copy = bool(details.get("user_edited_copy_to", False))
        user_edited_addr = bool(details.get("user_edited_addressee", False))
        ref_cleared = bool(details.get("draft_ref_cleared", False))
        missing_details = [
            str(m).strip()
            for m in (details.get("missing_details") or [])
            if str(m).strip()
        ]

        if not user_edited_sig:
            structured.signatory = default_sig
        if not user_edited_copy:
            structured.copy_to = list(default_copy)
        if not user_edited_ref and not ref_cleared:
            structured.ref_no = proposed_ref

        display_msgs = _dedupe_display_messages(saved.get("display_messages", []))
        truly_restored = bool(
            display_msgs or structured.subject.strip() or structured.paragraphs
        )

        agent_state = AgentState(
            contents=contents,
            draft_subject=structured.subject,
            draft_body=structured.as_plain_body(),
            draft_ref_no=structured.ref_no,
            draft_issue_date=structured.issue_date,
            draft_paragraphs=list(structured.paragraphs),
            draft_encl=normalize_encl(structured.encl),
            draft_addressee=structured.addressee,
            draft_copy_to=list(structured.copy_to),
            draft_signatory=structured.signatory,
            draft_missing_details=missing_details,
            draft_ref_cleared=ref_cleared,
            user_edited_ref_no=user_edited_ref,
            user_edited_signatory=user_edited_sig,
            user_edited_copy_to=user_edited_copy,
            user_edited_addressee=user_edited_addr,
            synced_draft_subject=structured.subject,
            synced_draft_body=structured.as_plain_body(),
            pending_send_ready=saved.get("pending_send_ready", False),
            pending_question=saved.get("pending_question"),
            pending_tool_state=saved.get("pending_tool_state"),
        )
        agent_state.synced_draft_snapshot = agent_state.draft_snapshot()
        st.session_state["agent_state"] = agent_state
        st.session_state["display_messages"] = display_msgs
        st.session_state["pending_draft_subject"] = agent_state.draft_subject
        st.session_state["pending_draft_ref_no"] = agent_state.draft_ref_no
        st.session_state["pending_draft_issue_date"] = agent_state.draft_issue_date
        st.session_state["pending_draft_paragraphs"] = agent_state.draft_body
        st.session_state["pending_draft_encl"] = agent_state.draft_encl
        st.session_state["pending_draft_addressee"] = agent_state.draft_addressee
        st.session_state["pending_draft_copy_to"] = "\n".join(agent_state.draft_copy_to)
        st.session_state["pending_draft_signatory"] = agent_state.draft_signatory
    else:
        fresh_state = AgentState(
            draft_ref_no=proposed_ref,
            draft_issue_date=today_str,
            draft_signatory=default_sig,
            draft_copy_to=list(default_copy),
        )
        fresh_state.synced_draft_snapshot = fresh_state.draft_snapshot()
        st.session_state["agent_state"] = fresh_state
        st.session_state["display_messages"] = []
        st.session_state["pending_draft_subject"] = ""
        st.session_state["pending_draft_ref_no"] = proposed_ref
        st.session_state["pending_draft_issue_date"] = today_str
        st.session_state["pending_draft_paragraphs"] = ""
        st.session_state["pending_draft_encl"] = ""
        st.session_state["pending_draft_addressee"] = ""
        st.session_state["pending_draft_copy_to"] = "\n".join(default_copy)
        st.session_state["pending_draft_signatory"] = default_sig

    # Test mode is ALWAYS ON by default every time the app starts
    st.session_state["pending_agent_test_mode"] = True
    st.session_state["pending_dash_test_mode"] = True
    st.session_state["_saved_agent_test_mode"] = True
    st.session_state["_saved_dash_test_mode"] = True
    st.session_state["_last_active_test_mode"] = True

    st.session_state.setdefault("dark_mode", False)
    st.session_state.setdefault("ui_dark_mode_toggle", False)
    st.session_state.setdefault("uploaded_mails_raw", None)
    st.session_state.setdefault("uploaded_mails_parsed", None)
    st.session_state.setdefault("uploaded_mails_email_col", None)
    st.session_state.setdefault("_saved_agent_depts", [])
    st.session_state.setdefault("_saved_agent_years", [])
    st.session_state.setdefault("_saved_dash_depts", [])
    st.session_state.setdefault("_saved_dash_years", [])
    st.session_state.setdefault("_saved_dash_pdf_subject", "")
    st.session_state.setdefault("_saved_dash_pdf_message", DEFAULT_PDF_MESSAGE)
    st.session_state.setdefault("pending_agent_selected_depts", [])
    st.session_state.setdefault("pending_agent_selected_years", [])
    st.session_state.setdefault("pending_dash_selected_depts", [])
    st.session_state.setdefault("pending_dash_selected_years", [])
    st.session_state.setdefault("dash_pdf_info", None)
    st.session_state.setdefault("dash_pdf_last_sig", None)
    st.session_state.setdefault("pending_dash_pdf_subject", "")
    st.session_state.setdefault("pending_dash_pdf_message", DEFAULT_PDF_MESSAGE)
    st.session_state.setdefault("_last_dash_sent_sig", None)
    st.session_state.setdefault("_last_agent_sent_sig", None)
    st.session_state["api_error"] = None
    st.session_state["agent_last_send_report"] = None
    st.session_state["dash_last_send_report"] = None
    st.session_state["last_turn_logs"] = []
    st.session_state["agent_send_locked"] = False
    st.session_state["dash_send_locked"] = False
    st.session_state["pending_agent_real_send_confirmed"] = False
    st.session_state["pending_dash_real_send_confirmed"] = False
    st.session_state["pending_submission"] = None
    st.session_state["processed_submission_ids"] = set()
    st.session_state["_last_agent_filter_sig"] = None
    st.session_state["_just_restored_session"] = truly_restored
    st.session_state["_session_initialized"] = True


def reset_session(config: AppConfig) -> None:
    """Clear current circular draft/chat session from memory and SQLite."""
    clear_session_state(config.db_path)
    default_sig, default_copy = load_circular_defaults()
    today_str = datetime.now().strftime("%d.%m.%Y")
    proposed_ref = (
        peek_default_ref_no(config.db_path, config.ref_prefix)
        if config.ref_prefix
        else ""
    )
    fresh_state = AgentState(
        draft_ref_no=proposed_ref,
        draft_issue_date=today_str,
        draft_signatory=default_sig,
        draft_copy_to=list(default_copy),
    )
    fresh_state.synced_draft_snapshot = fresh_state.draft_snapshot()
    st.session_state["agent_state"] = fresh_state
    st.session_state["display_messages"] = []
    st.session_state["pending_draft_subject"] = ""
    st.session_state["pending_draft_ref_no"] = proposed_ref
    st.session_state["pending_draft_issue_date"] = today_str
    st.session_state["pending_draft_paragraphs"] = ""
    st.session_state["pending_draft_encl"] = ""
    st.session_state["pending_draft_addressee"] = ""
    st.session_state["pending_draft_copy_to"] = "\n".join(default_copy)
    st.session_state["pending_draft_signatory"] = default_sig
    st.session_state["pending_agent_test_mode"] = True
    st.session_state["_saved_agent_test_mode"] = True
    st.session_state["_last_active_test_mode"] = True
    st.session_state["pending_agent_real_send_confirmed"] = False
    st.session_state["agent_send_locked"] = False
    st.session_state["_last_agent_sent_sig"] = None
    st.session_state["agent_last_send_report"] = None
    st.session_state["_saved_agent_depts"] = []
    st.session_state["_saved_agent_years"] = []
    st.session_state["pending_agent_selected_depts"] = []
    st.session_state["pending_agent_selected_years"] = []
    st.session_state["_last_agent_filter_sig"] = None
    st.session_state["api_error"] = None
    st.session_state["last_turn_logs"] = []
    st.session_state["pending_submission"] = None
    st.session_state["processed_submission_ids"] = set()
    st.session_state["_just_restored_session"] = False


def apply_pending_widget_state(page_key: str = "agent") -> None:
    """Apply queued widget updates for the active page before its widgets are instantiated."""
    state: AgentState = st.session_state["agent_state"]
    parsed: ParsedMailsFile | None = st.session_state.get("uploaded_mails_parsed")

    if page_key == "agent":
        pending_map = (
            ("pending_draft_subject", "draft_subject_input"),
            ("pending_draft_ref_no", "draft_ref_no_input"),
            ("pending_draft_issue_date", "draft_issue_date_input"),
            ("pending_draft_paragraphs", "draft_paragraphs_input"),
            ("pending_draft_encl", "draft_encl_input"),
            ("pending_draft_addressee", "draft_addressee_input"),
            ("pending_draft_copy_to", "draft_copy_to_input"),
            ("pending_draft_signatory", "draft_signatory_input"),
            ("pending_agent_selected_depts", "agent_selected_depts"),
            ("pending_agent_selected_years", "agent_selected_years"),
            ("pending_agent_test_mode", "agent_test_mode_checkbox"),
            ("pending_agent_real_send_confirmed", "agent_real_send_confirmed"),
        )
        for pending_key, widget_key in pending_map:
            if pending_key in st.session_state:
                st.session_state[widget_key] = st.session_state.pop(pending_key)

        defaults: dict[str, Any] = {
            "draft_subject_input": state.draft_subject,
            "draft_ref_no_input": state.draft_ref_no,
            "draft_issue_date_input": state.draft_issue_date,
            "draft_paragraphs_input": state.draft_body,
            "draft_encl_input": state.draft_encl,
            "draft_addressee_input": state.draft_addressee,
            "draft_copy_to_input": "\n".join(state.draft_copy_to),
            "draft_signatory_input": state.draft_signatory,
            "agent_selected_depts": list(st.session_state.get("_saved_agent_depts", [])),
            "agent_selected_years": list(st.session_state.get("_saved_agent_years", [])),
            "agent_test_mode_checkbox": bool(st.session_state.get("_saved_agent_test_mode", True)),
        }
        for widget_key, default_val in defaults.items():
            if widget_key not in st.session_state:
                st.session_state[widget_key] = default_val

        if parsed is not None:
            valid_d = set(parsed.departments) if parsed.only_emails_mode else {"All", *parsed.departments}
            valid_y = set(parsed.years) if parsed.only_emails_mode else {"All", *parsed.years}
            st.session_state["agent_selected_depts"] = [
                v for v in (st.session_state.get("agent_selected_depts") or []) if v in valid_d
            ]
            st.session_state["agent_selected_years"] = [
                v for v in (st.session_state.get("agent_selected_years") or []) if v in valid_y
            ]

    elif page_key == "dashboard":
        pending_map = (
            ("pending_dash_selected_depts", "dash_selected_depts"),
            ("pending_dash_selected_years", "dash_selected_years"),
            ("pending_dash_pdf_subject", "dash_pdf_subject_input"),
            ("pending_dash_pdf_message", "dash_pdf_message_input"),
            ("pending_dash_test_mode", "dash_test_mode_checkbox"),
            ("pending_dash_real_send_confirmed", "dash_real_send_confirmed"),
        )
        for pending_key, widget_key in pending_map:
            if pending_key in st.session_state:
                st.session_state[widget_key] = st.session_state.pop(pending_key)

        defaults = {
            "dash_selected_depts": list(st.session_state.get("_saved_dash_depts", [])),
            "dash_selected_years": list(st.session_state.get("_saved_dash_years", [])),
            "dash_pdf_subject_input": str(st.session_state.get("_saved_dash_pdf_subject", "")),
            "dash_pdf_message_input": str(
                st.session_state.get("_saved_dash_pdf_message", DEFAULT_PDF_MESSAGE)
            ),
            "dash_test_mode_checkbox": bool(st.session_state.get("_saved_dash_test_mode", True)),
        }
        for widget_key, default_val in defaults.items():
            if widget_key not in st.session_state:
                st.session_state[widget_key] = default_val

        if parsed is not None:
            valid_d = set(parsed.departments) if parsed.only_emails_mode else {"All", *parsed.departments}
            valid_y = set(parsed.years) if parsed.only_emails_mode else {"All", *parsed.years}
            st.session_state["dash_selected_depts"] = [
                v for v in (st.session_state.get("dash_selected_depts") or []) if v in valid_d
            ]
            st.session_state["dash_selected_years"] = [
                v for v in (st.session_state.get("dash_selected_years") or []) if v in valid_y
            ]


def _sync_widgets_from_agent_state() -> None:
    """Queue widget updates from AgentState for the next rerun."""
    state: AgentState = st.session_state["agent_state"]
    st.session_state["pending_draft_subject"] = state.draft_subject
    st.session_state["pending_draft_ref_no"] = state.draft_ref_no
    st.session_state["pending_draft_issue_date"] = state.draft_issue_date
    st.session_state["pending_draft_paragraphs"] = state.draft_body
    st.session_state["pending_draft_encl"] = state.draft_encl
    st.session_state["pending_draft_addressee"] = state.draft_addressee
    st.session_state["pending_draft_copy_to"] = "\n".join(state.draft_copy_to)
    st.session_state["pending_draft_signatory"] = state.draft_signatory

    parsed: ParsedMailsFile | None = st.session_state.get("uploaded_mails_parsed")
    if parsed is not None:
        if state.selected_departments:
            matched_d = [d for d in state.selected_departments if d in parsed.departments]
            st.session_state["pending_agent_selected_depts"] = matched_d
        if state.selected_years:
            matched_y = [y for y in state.selected_years if y in parsed.years]
            st.session_state["pending_agent_selected_years"] = matched_y


def _extract_turn_logs(new_contents: list[Any], result: AgentTurnResult) -> list[str]:
    logs: list[str] = ["Reading your request"]
    for content in new_contents:
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is not None:
                logs.append(f"Tool: {fc.name}")
    if result.status == "needs_user":
        logs.append("Waiting for your answer")
    elif result.status == "completed":
        logs.append("Done")
    return logs


def _handle_agent_result(
    result: AgentTurnResult,
    config: AppConfig,
    turn_logs: list[str],
) -> None:
    display: list[dict[str, str]] = st.session_state["display_messages"]
    if result.status == "needs_user" and result.question:
        display.append({"role": "assistant", "content": result.question})
    elif result.reply_text:
        display.append({"role": "assistant", "content": result.reply_text})

    st.session_state["last_turn_logs"] = turn_logs
    _sync_widgets_from_agent_state()
    persist_current_session(config.db_path)


def _render_top_bar(
    config: AppConfig,
    *,
    apply_pending: bool = True,
    page_key: str = "dashboard",
) -> None:
    if apply_pending:
        apply_pending_widget_state(page_key)
    if page_key == "agent":
        test_mode = bool(
            st.session_state.get(
                "agent_test_mode_checkbox",
                st.session_state.get("_saved_agent_test_mode", True),
            )
        )
    elif page_key == "dashboard":
        test_mode = bool(
            st.session_state.get(
                "dash_test_mode_checkbox",
                st.session_state.get("_saved_dash_test_mode", True),
            )
        )
    else:
        test_mode = bool(st.session_state.get("_last_active_test_mode", True))
    st.session_state["_last_active_test_mode"] = test_mode
    injected_dark = bool(st.session_state.get("_injected_dark_mode", False))
    toggled_dark, new_clicked = render_top_status_bar(
        test_mode=test_mode,
        sender_address=config.sender_email,
        dark_mode=injected_dark,
    )
    if toggled_dark != injected_dark:
        st.session_state["dark_mode"] = toggled_dark
        st.session_state["_injected_dark_mode"] = toggled_dark
        inject_theme(dark_mode=toggled_dark)
    if new_clicked:
        reset_session(config)
        st.toast("Started a new circular.")
        st.rerun()


def _parse_utc_ts(ts: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _clear_uploaded_mails_session() -> None:
    st.session_state["uploaded_mails_raw"] = None
    st.session_state["uploaded_mails_parsed"] = None
    st.session_state["uploaded_mails_email_col"] = None
    st.session_state["_saved_agent_depts"] = []
    st.session_state["_saved_agent_years"] = []
    st.session_state["_saved_dash_depts"] = []
    st.session_state["_saved_dash_years"] = []
    st.session_state["pending_agent_selected_depts"] = []
    st.session_state["pending_agent_selected_years"] = []
    st.session_state["pending_dash_selected_depts"] = []
    st.session_state["pending_dash_selected_years"] = []
    st.session_state["_last_agent_filter_sig"] = None
    st.session_state["agent_send_locked"] = False
    st.session_state["dash_send_locked"] = False


def _render_mails_uploader_control(prefix: str, state: AgentState | None = None) -> None:
    """Render file uploader (all 8 formats, 10 MB limit), Remove file, and conditional fallback picker."""
    allowed_exts = [ext.lstrip(".") for ext in ALLOWED_MAIL_EXTENSIONS]
    uploaded = st.file_uploader(
        "Upload mails",
        type=allowed_exts,
        key=f"{prefix}_mails_uploader",
        help=_UPLOADED_MAILS_HELP,
    )
    st.caption(_UPLOADED_MAILS_HELP)

    if uploaded is not None:
        raw_sig = (uploaded.name, uploaded.getvalue())
        prev_sig = st.session_state.get("uploaded_mails_raw")
        if prev_sig is None or prev_sig[0] != raw_sig[0] or prev_sig[1] != raw_sig[1]:
            try:
                parsed_new = parse_mails_upload(raw_sig[1], raw_sig[0])
                st.session_state["uploaded_mails_raw"] = raw_sig
                st.session_state["uploaded_mails_parsed"] = parsed_new
                st.session_state["uploaded_mails_email_col"] = None

                # Nothing is selected by default unless Agent prompt already requested specific dept/year
                pre_d: list[str] = []
                pre_y: list[str] = []
                if prefix == "agent" and state is not None and not parsed_new.needs_email_mapping:
                    pre_d = [d for d in state.selected_departments if d in parsed_new.departments]
                    pre_y = [y for y in state.selected_years if y in parsed_new.years]

                st.session_state["_saved_agent_depts"] = list(pre_d)
                st.session_state["_saved_agent_years"] = list(pre_y)
                st.session_state["_saved_dash_depts"] = []
                st.session_state["_saved_dash_years"] = []
                st.session_state["pending_agent_selected_depts"] = list(pre_d)
                st.session_state["pending_agent_selected_years"] = list(pre_y)
                st.session_state["pending_dash_selected_depts"] = []
                st.session_state["pending_dash_selected_years"] = []
                st.session_state["agent_send_locked"] = False
                st.session_state["dash_send_locked"] = False
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    parsed: ParsedMailsFile | None = st.session_state.get("uploaded_mails_parsed")
    if parsed is not None:
        if st.button("Remove file", key=f"{prefix}_remove_mails_btn"):
            _clear_uploaded_mails_session()
            st.rerun()

        # Show column picker ONLY when automatic detection truly fails for an uploaded file
        if parsed.needs_email_mapping and parsed.available_columns:
            if parsed.auto_detect_reason:
                st.caption(parsed.auto_detect_reason)
            chosen = st.selectbox(
                "Email column",
                options=["", *parsed.available_columns],
                key=f"{prefix}_email_col_select",
            )
            if chosen:
                raw_sig = st.session_state.get("uploaded_mails_raw")
                if raw_sig is not None:
                    try:
                        remapped = parse_mails_upload(
                            raw_sig[1], raw_sig[0], email_column=chosen
                        )
                        st.session_state["uploaded_mails_parsed"] = remapped
                        st.session_state["uploaded_mails_email_col"] = chosen
                        st.session_state["_saved_agent_depts"] = []
                        st.session_state["_saved_agent_years"] = []
                        st.session_state["_saved_dash_depts"] = []
                        st.session_state["_saved_dash_years"] = []
                        st.session_state["pending_agent_selected_depts"] = []
                        st.session_state["pending_agent_selected_years"] = []
                        st.session_state["pending_dash_selected_depts"] = []
                        st.session_state["pending_dash_selected_years"] = []
                        st.session_state["agent_send_locked"] = False
                        st.session_state["dash_send_locked"] = False
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))


def _checklist_options(parsed: ParsedMailsFile, dim: str) -> list[str]:
    items = parsed.departments if dim == "dept" else parsed.years
    if not items:
        return []
    if parsed.only_emails_mode:
        return list(items)
    return ["All", *items]


def _render_dept_checklist_in_col(prefix: str, parsed: ParsedMailsFile | None) -> list[str]:
    if parsed is None or parsed.needs_email_mapping:
        return []
    if not parsed.has_department or not parsed.departments:
        return []
    return st.multiselect(
        "Departments",
        options=_checklist_options(parsed, "dept"),
        key=f"{prefix}_selected_depts",
    )


def _render_year_checklist_in_col(prefix: str, parsed: ParsedMailsFile | None) -> list[str]:
    if parsed is None or parsed.needs_email_mapping:
        return []
    if not parsed.has_year or not parsed.years:
        return []
    return st.multiselect(
        "Years",
        options=_checklist_options(parsed, "year"),
        key=f"{prefix}_selected_years",
    )


def _render_delivery_report(report: SendReport) -> None:
    mode_label = "Test mode" if report.is_test else "LIVE SEND"
    if report.status == "sent":
        render_banner(
            "success",
            f"{mode_label} Sent",
            f"{report.sent_count}/{report.recipient_count} accepted by Brevo. "
            "Check History to inspect delivery logs.",
        )
    elif report.status == "partial":
        render_banner(
            "warning",
            f"{mode_label} Partial",
            f"{report.sent_count} sent, {report.failed_count} failed.",
        )
    else:
        first_err = (
            report.failed_recipients[0]["error_reason"]
            if report.failed_recipients
            else "Unknown delivery error."
        )
        render_banner(
            "error",
            f"{mode_label} Failed",
            f"0 accepted by Brevo ({first_err}). Check your BREVO_API_KEY, verified sender email, or recipient addresses.",
        )
    st.caption(
        "Note: 'Sent' means Brevo accepted the email for delivery; later bounces cannot be detected here."
    )
    if report.failed_recipients:
        st.dataframe(report.failed_recipients, width="stretch", hide_index=True)


def _render_missing_asset_warning(config: AppConfig) -> None:
    missing_assets = check_pdf_assets(config.assets_dir)
    if missing_assets:
        render_banner(
            "warning",
            "PDF Template Asset Warning",
            "Missing required template asset(s): " + "; ".join(missing_assets),
        )


# ---------------------------------------------------------------------------
# 1. DASHBOARD PAGE (4-block Send another PDF row + Full-width send controls)
# ---------------------------------------------------------------------------


def _render_dashboard_send_pdf_section(config: AppConfig) -> None:
    """Render Dashboard 'Send another PDF': 4 side-by-side blocks + full-width controls below."""
    st.markdown("### Send another PDF")
    with st.container(border=True):
        # One horizontal row of four blocks side by side:
        # (1) PDF, (2) Upload mails, (3) Departments, (4) Years
        col_pdf, col_mails, col_depts, col_years = st.columns(
            [1.15, 1.15, 0.9, 0.9], gap="medium"
        )

        with col_pdf:
            uploaded_pdf = st.file_uploader(
                "Upload PDF",
                type=["pdf"],
                key="dash_pdf_uploader",
            )
            st.caption("10 MB per file • Max 10 pages")
            if uploaded_pdf is not None:
                pdf_raw = uploaded_pdf.getvalue()
                pdf_sig = (uploaded_pdf.name, len(pdf_raw))
                if pdf_sig != st.session_state.get("dash_pdf_last_sig"):
                    try:
                        info = validate_uploaded_pdf(pdf_raw, uploaded_pdf.name)
                        st.session_state["dash_pdf_info"] = info
                        st.session_state["dash_pdf_last_sig"] = pdf_sig
                        st.session_state["pending_dash_pdf_subject"] = info.default_subject
                        st.session_state["pending_dash_pdf_message"] = DEFAULT_PDF_MESSAGE
                        st.session_state["dash_send_locked"] = False
                        st.session_state["pending_dash_real_send_confirmed"] = False
                        st.rerun()
                    except ValueError as exc:
                        st.session_state["dash_pdf_info"] = None
                        st.session_state["dash_pdf_last_sig"] = pdf_sig
                        render_banner("error", "Invalid PDF", str(exc))

            pdf_info: UploadedPdfInfo | None = st.session_state.get("dash_pdf_info")
            if pdf_info is not None:
                st.image(pdf_info.page1_preview_png, width=210)
                st.caption(
                    f"{html.escape(pdf_info.filename, quote=True)} ({pdf_info.page_count}p)"
                )
                if st.button("Clear PDF", key="dash_clear_pdf_btn"):
                    st.session_state["dash_pdf_info"] = None
                    st.session_state["dash_pdf_last_sig"] = None
                    st.session_state["pending_dash_pdf_subject"] = ""
                    st.session_state["pending_dash_pdf_message"] = DEFAULT_PDF_MESSAGE
                    st.rerun()

        with col_mails:
            _render_mails_uploader_control("dash")

        parsed: ParsedMailsFile | None = st.session_state.get("uploaded_mails_parsed")

        with col_depts:
            sel_depts = _render_dept_checklist_in_col("dash", parsed)
            if parsed is None:
                st.markdown("**Departments**")
                st.caption("Upload mails first.")

        with col_years:
            sel_years = _render_year_checklist_in_col("dash", parsed)
            if parsed is None:
                st.markdown("**Years**")
                st.caption("Upload mails first.")

        st.session_state["_saved_dash_depts"] = list(sel_depts)
        st.session_state["_saved_dash_years"] = list(sel_years)

        resolved_depts = (
            resolve_checklist_selection(sel_depts, parsed.departments)
            if parsed is not None and parsed.has_department
            else []
        )
        resolved_years = (
            resolve_checklist_selection(sel_years, parsed.years)
            if parsed is not None and parsed.has_year
            else []
        )
        filtered_recipients = filter_recipients(parsed, sel_depts, sel_years)

        # Full-width below the 4-block row: Email subject, short message, Test mode, Send
        dash_subject = st.text_input(
            "Email subject",
            key="dash_pdf_subject_input",
            placeholder="Circular subject line...",
        )
        dash_message = st.text_area(
            "Message",
            key="dash_pdf_message_input",
            height=90,
            placeholder=DEFAULT_PDF_MESSAGE,
        )
        st.session_state["_saved_dash_pdf_subject"] = dash_subject
        st.session_state["_saved_dash_pdf_message"] = dash_message

        dash_test_mode = st.toggle(
            f"Test mode (send only to {config.sender_email})",
            key="dash_test_mode_checkbox",
        )
        st.session_state["_saved_dash_test_mode"] = bool(dash_test_mode)
        st.session_state["_last_active_test_mode"] = bool(dash_test_mode)

        real_confirmed = True
        if not dash_test_mode:
            render_banner(
                "warning",
                f"LIVE SEND to {len(filtered_recipients)} recipient(s)",
                f"Test mode is OFF. Sending will email {len(filtered_recipients)} real address(es) via Brevo.",
            )
            real_confirmed = st.checkbox(
                f"I confirm LIVE SEND to {len(filtered_recipients)} recipient(s)",
                key="dash_real_send_confirmed",
            )

        sent_24h = get_sent_count_last_24h(config.db_path)
        planned = 1 if dash_test_mode else len(filtered_recipients)
        if sent_24h + planned >= DAILY_WARNING_THRESHOLD:
            render_banner(
                "warning",
                "Daily Limit Warning",
                f"24h total will reach {sent_24h + planned} (Brevo free plan limit: {DAILY_RECIPIENT_LIMIT}/day).",
            )

        pdf_info = st.session_state.get("dash_pdf_info")
        current_dash_sig = (
            pdf_info.sha256 if pdf_info else "",
            dash_subject.strip(),
            dash_message.strip(),
            tuple(resolved_depts),
            tuple(resolved_years),
            tuple(filtered_recipients),
            dash_test_mode,
        )
        if (
            st.session_state.get("dash_send_locked")
            and current_dash_sig != st.session_state.get("_last_dash_sent_sig")
        ):
            st.session_state["dash_send_locked"] = False

        disable_reason: str | None = None
        if pdf_info is None:
            disable_reason = "Upload another PDF or choose an existing PDF below."
        elif parsed is None:
            disable_reason = "Upload your mails file first."
        elif parsed.needs_email_mapping:
            disable_reason = "Select the email column in your uploaded mails file."
        elif not resolved_depts and not resolved_years:
            disable_reason = "Select at least one department or year."
        elif len(filtered_recipients) == 0:
            disable_reason = "No valid recipients match the current selection."
        elif not dash_subject.strip():
            disable_reason = "Enter an email subject."
        elif not dash_message.strip():
            disable_reason = "Enter a short plain-text email message."
        elif not dash_test_mode and not real_confirmed:
            disable_reason = "Confirm the LIVE SEND checkbox above."
        elif st.session_state.get("dash_send_locked", False):
            disable_reason = "Already sent — change the PDF, subject, or selection to send again."

        can_send_pdf = disable_reason is None
        if filtered_recipients:
            noun = "recipient" if len(filtered_recipients) == 1 else "recipients"
            send_pdf_label = f"Send PDF to {len(filtered_recipients)} {noun}"
        else:
            send_pdf_label = "Send PDF"

        send_pdf_clicked = st.button(
            send_pdf_label,
            type="primary",
            disabled=not can_send_pdf,
            use_container_width=True,
            key="dash_send_pdf_btn",
        )
        if disable_reason:
            st.caption(disable_reason)

        if send_pdf_clicked and can_send_pdf:
            assert pdf_info is not None
            st.session_state["dash_send_locked"] = True
            st.session_state["_last_dash_sent_sig"] = current_dash_sig

            token = create_approval_token(
                subject=dash_subject.strip(),
                body=dash_message.strip(),
                recipients=filtered_recipients,
                is_test=dash_test_mode,
                secret=config.approval_secret,
                pdf_sha256=pdf_info.sha256,
                selected_departments=resolved_depts,
                selected_years=resolved_years,
            )

            progress_bar = st.progress(0, text="Sending PDF...")

            def _on_dash_progress(done: int, total: int) -> None:
                pct = int((done / max(total, 1)) * 100)
                progress_bar.progress(pct, text=f"Sent {done} of {total}")

            try:
                report = send_circular(
                    dash_subject.strip(),
                    dash_message.strip(),
                    filtered_recipients,
                    token,
                    is_test=dash_test_mode,
                    selected_departments=resolved_depts,
                    selected_years=resolved_years,
                    raw_pdf_bytes=pdf_info.pdf_bytes,
                    uploaded_pdf_name=pdf_info.filename,
                    is_uploaded=True,
                    source_page="Dashboard",
                    config=config,
                    progress_callback=_on_dash_progress,
                )
                progress_bar.progress(100, text="Done")
                st.session_state["dash_last_send_report"] = report
                if report.sent_count > 0:
                    st.toast("PDF circular sent!")
                else:
                    st.toast("PDF delivery failed — see details.")
                st.rerun()
            except (ApprovalRequiredError, ValueError) as exc:
                st.session_state["dash_send_locked"] = False
                render_banner("error", "Send Failed", str(exc))
            except Exception as exc:  # noqa: BLE001
                st.session_state["dash_send_locked"] = False
                logger.exception("Unexpected error sending uploaded PDF")
                render_banner("error", "Email Delivery Error", str(exc))

        if st.session_state.get("dash_last_send_report") is not None:
            _render_delivery_report(st.session_state["dash_last_send_report"])


def render_dashboard_page(config: AppConfig) -> None:
    """Render the Dashboard with Send another PDF and successfully dispatched circulars."""
    _render_top_bar(config, apply_pending=True, page_key="dashboard")
    head_col, cta_col = st.columns([4, 1], vertical_alignment="center")
    with head_col:
        render_page_header(
            "Dashboard",
            "Send circular PDFs and monitor your dispatched circulars.",
        )
    with cta_col:
        if st.button(
            "Create New Circular",
            type="primary",
            key="dash_create_top_btn",
            use_container_width=True,
        ):
            st.switch_page("pages/agent_page.py")

    _render_missing_asset_warning(config)

    all_rows = get_send_history(config.db_path, limit=200)
    sent_rows = [
        row for row in all_rows if row["status"] in ("sent", "partial") and row["sent_count"] > 0
    ]

    today_utc = datetime.now(timezone.utc).date()
    total_sent = len(sent_rows)
    total_reached = sum(int(r["sent_count"]) for r in sent_rows)
    sent_today = sum(
        1
        for r in sent_rows
        if (dt := _parse_utc_ts(r["timestamp"])) is not None and dt.date() == today_utc
    )
    total_attempted = sum(int(r["recipient_count"]) for r in sent_rows)
    success_rate = (total_reached / total_attempted) * 100.0 if total_attempted > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Circulars Sent", total_sent)
    m2.metric("Total Recipients Reached", total_reached)
    m3.metric("Circulars Sent Today", sent_today)
    m4.metric(
        "Successful Deliveries",
        f"{total_reached} ({success_rate:.0f}%)" if total_attempted else "0",
    )

    st.divider()
    _render_dashboard_send_pdf_section(config)
    st.divider()

    if not sent_rows:
        render_banner(
            "info",
            "No Circulars Sent Yet",
            "No circulars sent yet. Start by creating your first circular.",
        )
        if st.button("Create New Circular", type="primary", key="dash_create_empty_btn"):
            st.switch_page("pages/agent_page.py")
        return

    f1, f2 = st.columns([2, 1])
    with f1:
        title_query = (
            st.text_input(
                "Search by circular title",
                key="dash_search_title",
                placeholder="Filter sent circulars by title...",
            )
            .strip()
            .lower()
        )
    with f2:
        date_filter = st.selectbox(
            "Date filter",
            ["All dates", "Today", "Last 7 days", "Last 30 days"],
            key="dash_date_filter",
        )

    filtered: list[dict[str, Any]] = []
    for row in sent_rows:
        if title_query and title_query not in row["subject"].lower():
            continue
        dt = _parse_utc_ts(row["timestamp"])
        if date_filter == "Today" and (dt is None or dt.date() != today_utc):
            continue
        if date_filter == "Last 7 days" and (
            dt is None or dt.date() < today_utc - timedelta(days=7)
        ):
            continue
        if date_filter == "Last 30 days" and (
            dt is None or dt.date() < today_utc - timedelta(days=30)
        ):
            continue
        filtered.append(row)

    st.markdown("### Sent Circulars")
    if not filtered:
        render_banner("info", "No Matches", "No sent circulars match your filter.")
        return

    total_pages = max(1, (len(filtered) + DASHBOARD_PAGE_SIZE - 1) // DASHBOARD_PAGE_SIZE)
    page_num = max(1, min(int(st.session_state.get("dash_page_num", 1)), total_pages))
    st.session_state["dash_page_num"] = page_num
    page_rows = filtered[(page_num - 1) * DASHBOARD_PAGE_SIZE : page_num * DASHBOARD_PAGE_SIZE]

    for row in page_rows:
        with st.container(border=True):
            cols = st.columns([2.6, 1.8, 1.1, 1.2, 2.6], vertical_alignment="center")
            cols[0].markdown(f"**{html.escape(row['subject'])}**")
            cols[1].caption(row["timestamp"])
            cols[2].write(f"{row['sent_count']} / {row['recipient_count']} sent")
            badges = status_chip("Test mode") if row["is_test"] else status_chip("LIVE SEND", accent=True)
            if row.get("is_uploaded"):
                badges = f"{badges} {status_chip('Uploaded')}"
            cols[3].markdown(badges, unsafe_allow_html=True)

            with cols[4]:
                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("View Details", key=f"dash_view_{row['id']}", use_container_width=True):
                        cur = st.session_state.get("dash_selected_id")
                        st.session_state["dash_selected_id"] = None if cur == row["id"] else row["id"]
                with b2:
                    pdf_file = Path(row["pdf_path"])
                    if pdf_file.exists():
                        st.download_button(
                            "Download PDF",
                            data=pdf_file.read_bytes(),
                            file_name=pdf_file.name,
                            mime="application/pdf",
                            key=f"dash_pdf_{row['id']}",
                            use_container_width=True,
                        )
                    else:
                        st.caption("No PDF")
                with b3:
                    pdf_file = Path(row["pdf_path"])
                    if st.button(
                        "Send",
                        type="primary",
                        key=f"dash_resend_{row['id']}",
                        disabled=not pdf_file.exists(),
                        use_container_width=True,
                    ):
                        try:
                            loaded_info = validate_uploaded_pdf(
                                pdf_file.read_bytes(),
                                row.get("pdf_name") or pdf_file.name,
                            )
                            st.session_state["dash_pdf_info"] = loaded_info
                            st.session_state["dash_pdf_last_sig"] = (
                                loaded_info.filename,
                                len(loaded_info.pdf_bytes),
                            )
                            st.session_state["pending_dash_pdf_subject"] = row["subject"]
                            st.session_state["pending_dash_pdf_message"] = DEFAULT_PDF_MESSAGE
                            st.session_state["dash_send_locked"] = False
                            st.toast(f"Loaded '{loaded_info.filename}' into Send another PDF.")
                            st.rerun()
                        except ValueError as exc:
                            render_banner("error", "Cannot Load PDF", str(exc))

        if st.session_state.get("dash_selected_id") == row["id"]:
            with st.container(border=True):
                pdf_file = Path(row["pdf_path"])
                preview_imgs: list[bytes] = []
                if pdf_file.exists():
                    try:
                        preview_imgs = render_pdf_pages_as_images(pdf_file.read_bytes())
                    except Exception:  # noqa: BLE001
                        preview_imgs = []
                if not preview_imgs:
                    fallback_pdf = render_circular_pdf_bytes(
                        subject=row["subject"],
                        body=row["body"],
                        date_str=row["timestamp"][:10],
                        institution_name=config.institution_name,
                        assets_dir=config.assets_dir,
                        demo_mark=config.demo_mark,
                    )
                    preview_imgs = render_pdf_pages_as_images(fallback_pdf)
                for idx, img_bytes in enumerate(preview_imgs, start=1):
                    if len(preview_imgs) > 1:
                        st.caption(f"Page {idx} of {len(preview_imgs)}")
                    st.image(img_bytes, use_container_width=True)
                logs = get_send_recipients_log(config.db_path, row["id"])
                if logs:
                    st.dataframe(
                        [
                            {
                                "Status": "✓ Sent" if l["status"] == "sent" else "✕ Failed",
                                "Email": l["email"],
                                "Error reason": l["error_reason"] or "",
                            }
                            for l in logs
                        ],
                        width="stretch",
                        hide_index=True,
                    )

    if total_pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1], vertical_alignment="center")
        with p1:
            if st.button("Previous", disabled=page_num <= 1, key="dash_prev"):
                st.session_state["dash_page_num"] = page_num - 1
                st.rerun()
        with p2:
            st.caption(f"Page {page_num} of {total_pages}")
        with p3:
            if st.button("Next", disabled=page_num >= total_pages, key="dash_next"):
                st.session_state["dash_page_num"] = page_num + 1
                st.rerun()


# ---------------------------------------------------------------------------
# 2. AGENT PAGE (Chat Left + PDF Preview & Approve/Send Middle + Mails Column Right)
# ---------------------------------------------------------------------------


def _on_chat_submit() -> None:
    raw = (st.session_state.get("agent_chat_input") or "").strip()
    if raw:
        st.session_state["pending_submission"] = {
            "id": uuid.uuid4().hex,
            "kind": "chat",
            "text": raw,
        }


def _on_answer_submit() -> None:
    raw = (st.session_state.get("ask_user_answer_input") or "").strip()
    if raw:
        st.session_state["pending_submission"] = {
            "id": uuid.uuid4().hex,
            "kind": "answer",
            "text": raw,
        }
        st.session_state["ask_user_answer_input"] = ""
    else:
        st.session_state["empty_answer_warning"] = True


def render_agent_page(config: AppConfig) -> None:
    """Render 3-column Agent: Chat left, PDF Preview + direct Send middle, Mails column right."""
    state: AgentState = st.session_state["agent_state"]

    _render_top_bar(config, apply_pending=True, page_key="agent")
    if st.session_state.pop("_just_restored_session", False):
        st.toast("Restored your previous circular.")

    render_page_header(
        "Circular Agent",
        "Draft your circular on the left, review and send it in the middle, and upload/select recipients on the right.",
    )
    _render_missing_asset_warning(config)

    if st.session_state.get("api_error"):
        render_banner(
            "error",
            "Gemini API Error",
            f"{st.session_state['api_error']} Please try again.",
        )

    chat_col, preview_col, side_col = st.columns([1.05, 1.35, 0.95], gap="medium")

    # ---------------- RIGHT MAILS COLUMN: UPLOAD ON TOP + DEPTS & YEARS SIDE BY SIDE ----------------
    with side_col:
        _render_mails_uploader_control("agent", state=state)
        parsed_mails: ParsedMailsFile | None = st.session_state.get("uploaded_mails_parsed")
        d_col, y_col = st.columns(2, gap="small")
        with d_col:
            sel_depts = _render_dept_checklist_in_col("agent", parsed_mails)
            if parsed_mails is None:
                st.markdown("**Departments**")
                st.caption("Upload mails first.")
        with y_col:
            sel_years = _render_year_checklist_in_col("agent", parsed_mails)
            if parsed_mails is None:
                st.markdown("**Years**")
                st.caption("Upload mails first.")

    resolved_depts = (
        resolve_checklist_selection(sel_depts, parsed_mails.departments)
        if parsed_mails is not None and parsed_mails.has_department
        else []
    )
    resolved_years = (
        resolve_checklist_selection(sel_years, parsed_mails.years)
        if parsed_mails is not None and parsed_mails.has_year
        else []
    )

    # Sync addressee dynamically when user changes Dept/Year selection (if not custom edited)
    current_filter_sig = (
        parsed_mails.filename if parsed_mails else None,
        tuple(resolved_depts),
        tuple(resolved_years),
    )
    prev_filter_sig = st.session_state.get("_last_agent_filter_sig")
    if (
        parsed_mails is not None
        and (resolved_depts or resolved_years)
        and current_filter_sig != prev_filter_sig
    ):
        st.session_state["_last_agent_filter_sig"] = current_filter_sig
        state.selected_departments = list(resolved_depts)
        state.selected_years = list(resolved_years)
        if not state.user_edited_addressee:
            computed_addr = format_addressee_from_selection(
                resolved_depts,
                resolved_years,
                parsed_mails.departments,
                parsed_mails.years,
            )
            if computed_addr != st.session_state.get("draft_addressee_input", ""):
                state.draft_addressee = computed_addr
                st.session_state["draft_addressee_input"] = computed_addr
                persist_current_session(config.db_path)
    elif prev_filter_sig is None:
        st.session_state["_last_agent_filter_sig"] = current_filter_sig

    filtered_recipients = filter_recipients(parsed_mails, sel_depts, sel_years)
    st.session_state["_saved_agent_depts"] = list(sel_depts)
    st.session_state["_saved_agent_years"] = list(sel_years)

    # ---------------- LEFT: CHAT ----------------
    with chat_col:
        h_left, h_clear = st.columns([3, 1], vertical_alignment="center")
        with h_left:
            st.markdown("### 1. Chat")
        with h_clear:
            if st.button("Clear chat", key="clear_conv_btn", use_container_width=True):
                reset_session(config)
                st.rerun()

        display_msgs = st.session_state.get("display_messages", [])
        if not display_msgs:
            render_chat_message(
                "assistant",
                "Hello! I'm your Circular Agent. Tell me what circular you want to create, "
                "and I'll draft it in the preview.",
            )
        else:
            for msg in display_msgs:
                render_chat_message(msg["role"], msg["content"])

        if state.pending_question:
            render_question_card(state.pending_question)
            with st.form("ask_user_answer_form"):
                st.text_area(
                    "Your answer",
                    key="ask_user_answer_input",
                    height=95,
                    placeholder="Provide the topic or details here...",
                )
                st.form_submit_button("Submit answer", on_click=_on_answer_submit)
            if st.session_state.pop("empty_answer_warning", False):
                render_banner("warning", "Missing Answer", "Please enter your answer first.")

        prompt_text = st.chat_input(
            "e.g. Circular for classes reopening on 4 January 2027...",
            key="agent_chat_input",
            disabled=bool(state.pending_question),
            on_submit=_on_chat_submit,
        )

        sub = st.session_state.pop("pending_submission", None)
        if sub is None and prompt_text and prompt_text.strip():
            sub = {
                "id": f"fallback:{len(display_msgs)}:{prompt_text.strip()}",
                "kind": "chat",
                "text": prompt_text.strip(),
            }

        processed_ids: set[str] = st.session_state.setdefault("processed_submission_ids", set())
        if sub is not None and sub["id"] not in processed_ids:
            processed_ids.add(sub["id"])
            st.session_state["api_error"] = None
            st.session_state["display_messages"].append(
                {"role": "user", "content": sub["text"]}
            )

            avail_d = parsed_mails.departments if parsed_mails else []
            avail_y = parsed_mails.years if parsed_mails else []
            prompt_depts, prompt_years = extract_dept_year_mentions(
                sub["text"], avail_d, avail_y
            )
            if prompt_depts:
                state.selected_departments = prompt_depts
            if prompt_years:
                state.selected_years = prompt_years

            try:
                is_answer = sub["kind"] == "answer"
                with st.status("Drafting circular...", expanded=True) as status:
                    status.write("Thinking...")
                    prev_len = len(state.contents)
                    if is_answer:
                        result = resume_agent_with_user_answer(
                            sub["text"], config=config, state=state
                        )
                    else:
                        result = run_agent_turn(
                            sub["text"], config=config, state=state
                        )
                    logs = _extract_turn_logs(state.contents[prev_len:], result)
                    for entry in logs[1:]:
                        status.write(entry)
                    status.update(
                        label="Waiting for your answer"
                        if result.status == "needs_user"
                        else "Preview updated",
                        state="complete",
                    )
                _handle_agent_result(result, config, logs)
            except AgentAPIError as exc:
                st.session_state["api_error"] = str(exc)
                persist_current_session(config.db_path)
            st.rerun()

    # ---------------- MIDDLE: PDF PREVIEW + EDIT DETAILS + DIRECT APPROVE & SEND ----------------
    with preview_col:
        st.markdown("### 2. Circular Preview")

        with st.expander("Edit details", expanded=False):
            edited_subject = st.text_input(
                "Subject (Email subject line)",
                key="draft_subject_input",
                placeholder="Circular subject...",
            )
            c_ref, c_date = st.columns(2)
            with c_ref:
                edited_ref_no = st.text_input(
                    "Ref No (clear to omit)",
                    key="draft_ref_no_input",
                    placeholder="e.g. AUS/Registrar/GC/2026/154",
                )
            with c_date:
                edited_issue_date = st.text_input(
                    "Issue Date (DD.MM.YYYY)",
                    key="draft_issue_date_input",
                    placeholder="DD.MM.YYYY",
                )
            edited_paragraphs_text = st.text_area(
                "Paragraphs (separate paragraphs with a blank line)",
                key="draft_paragraphs_input",
                height=190,
                placeholder="Body paragraphs...",
            )
            c_to, c_sig = st.columns(2)
            with c_to:
                edited_addressee = st.text_input(
                    "To (Addressee)",
                    key="draft_addressee_input",
                    placeholder="e.g. All the Staff members",
                )
            with c_sig:
                edited_signatory = st.text_input(
                    "Signatory",
                    key="draft_signatory_input",
                    placeholder="e.g. REGISTRAR",
                )
            edited_encl = st.text_input(
                "Encl (optional)",
                key="draft_encl_input",
                placeholder="Optional enclosure description...",
            )
            edited_copy_to_text = st.text_area(
                "Copy to (optional, one per line)",
                key="draft_copy_to_input",
                height=90,
                placeholder="Optional copy-to recipients, one per line...",
            )

        default_sig, default_copy = load_circular_defaults()
        proposed_ref = (
            peek_default_ref_no(config.db_path, config.ref_prefix)
            if config.ref_prefix
            else ""
        )
        paragraphs_list = [
            p.strip() for p in edited_paragraphs_text.split("\n\n") if p.strip()
        ]
        copy_to_list = [
            line.strip() for line in edited_copy_to_text.splitlines() if line.strip()
        ]
        clean_ref = edited_ref_no.strip()
        clean_sig = edited_signatory.strip()
        clean_encl = normalize_encl(edited_encl)
        clean_addr = edited_addressee.strip()

        if not clean_ref and proposed_ref:
            state.draft_ref_cleared = True
            state.user_edited_ref_no = False
        elif clean_ref != proposed_ref:
            state.user_edited_ref_no = True
            state.draft_ref_cleared = False
        else:
            state.user_edited_ref_no = False
            state.draft_ref_cleared = False

        state.user_edited_signatory = bool(clean_sig and clean_sig != default_sig)
        state.user_edited_copy_to = copy_to_list != default_copy
        if clean_addr and clean_addr != state.draft_addressee:
            state.user_edited_addressee = True

        state.draft_subject = edited_subject
        state.draft_body = "\n\n".join(paragraphs_list)
        state.draft_ref_no = clean_ref
        state.draft_issue_date = edited_issue_date.strip()
        state.draft_paragraphs = paragraphs_list
        state.draft_encl = clean_encl
        state.draft_addressee = clean_addr
        state.draft_copy_to = copy_to_list
        state.draft_signatory = clean_sig

        current_draft = CircularData(
            subject=edited_subject,
            paragraphs=paragraphs_list,
            ref_no=clean_ref,
            issue_date=edited_issue_date,
            signatory=clean_sig,
            addressee=clean_addr,
            encl=clean_encl,
            copy_to=copy_to_list,
        )
        has_draft = bool(edited_subject.strip() and paragraphs_list)

        pdf_bytes: bytes | None = None
        if has_draft:
            if state.draft_missing_details:
                missing_str = ", ".join(html.escape(m) for m in state.draft_missing_details)
                st.caption(
                    f"Not included yet: {missing_str}. Type them in the chat to add them."
                )

            pdf_bytes = render_circular_pdf_bytes(
                current_draft,
                institution_name=config.institution_name,
                assets_dir=config.assets_dir,
                demo_mark=config.demo_mark,
            )
            preview_images = render_pdf_pages_as_images(pdf_bytes)
            with st.container(border=True):
                for idx, img_bytes in enumerate(preview_images, start=1):
                    if len(preview_images) > 1:
                        st.caption(f"Page {idx} of {len(preview_images)}")
                    st.image(img_bytes, use_container_width=True)
            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name="circular_preview.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            with st.container(border=True):
                st.caption(
                    "Official PDF Preview — ask Circular Agent to draft a circular to see the formatted PDF sheet here."
                )

        # Directly under the circular preview (full width of preview column),
        # with the Test mode switch next to it.
        agent_pdf_sha = hashlib.sha256(pdf_bytes).hexdigest() if pdf_bytes is not None else ""
        agent_email_body = compose_circular_email_body(current_draft) if has_draft else ""

        send_col, mode_col = st.columns([2.2, 1.15], gap="small", vertical_alignment="center")
        with mode_col:
            agent_test_mode = st.toggle(
                "Test mode",
                key="agent_test_mode_checkbox",
                help=f"When ON, sends only to {config.sender_email}",
            )
            st.session_state["_saved_agent_test_mode"] = bool(agent_test_mode)
            st.session_state["_last_active_test_mode"] = bool(agent_test_mode)

        real_confirmed_val = (
            True
            if agent_test_mode
            else bool(st.session_state.get("agent_real_send_confirmed", False))
        )
        current_agent_sig = (
            agent_pdf_sha,
            edited_subject.strip(),
            agent_email_body.strip(),
            tuple(resolved_depts),
            tuple(resolved_years),
            tuple(filtered_recipients),
            agent_test_mode,
        )
        if (
            st.session_state.get("agent_send_locked")
            and current_agent_sig != st.session_state.get("_last_agent_sent_sig")
        ):
            st.session_state["agent_send_locked"] = False

        agent_disable_reason: str | None = None
        if not has_draft:
            agent_disable_reason = "Generate or enter a circular draft first."
        elif parsed_mails is None:
            agent_disable_reason = "Upload your mails file first."
        elif parsed_mails.needs_email_mapping:
            agent_disable_reason = "Select the email column in your uploaded mails file."
        elif not resolved_depts and not resolved_years:
            agent_disable_reason = "Select at least one department or year."
        elif len(filtered_recipients) == 0:
            agent_disable_reason = "No valid recipients match the current selection."
        elif not agent_test_mode and not real_confirmed_val:
            agent_disable_reason = "Confirm the LIVE SEND checkbox below."
        elif st.session_state.get("agent_send_locked", False):
            agent_disable_reason = "Already sent — edit the circular or selection to send again."

        can_send_agent = agent_disable_reason is None
        if filtered_recipients:
            noun = "recipient" if len(filtered_recipients) == 1 else "recipients"
            approve_label = f"Approve and send to {len(filtered_recipients)} {noun}"
        else:
            approve_label = "Approve and send"

        with send_col:
            approve_clicked = st.button(
                approve_label,
                type="primary",
                disabled=not can_send_agent,
                use_container_width=True,
                key="agent_approve_send_btn",
            )

        if not agent_test_mode:
            render_banner(
                "warning",
                f"LIVE SEND to {len(filtered_recipients)} recipient(s)",
                f"Test mode is OFF. Approving will email {len(filtered_recipients)} real address(es) via Brevo.",
            )
            confirmed_now = st.checkbox(
                f"I confirm LIVE SEND to {len(filtered_recipients)} recipient(s)",
                key="agent_real_send_confirmed",
            )
            if confirmed_now != real_confirmed_val:
                st.rerun()

        sent_24h_agent = get_sent_count_last_24h(config.db_path)
        planned_agent = 1 if agent_test_mode else len(filtered_recipients)
        if sent_24h_agent + planned_agent >= DAILY_WARNING_THRESHOLD:
            render_banner(
                "warning",
                "Daily Limit Warning",
                f"24h total will reach {sent_24h_agent + planned_agent} (Brevo free plan limit: {DAILY_RECIPIENT_LIMIT}/day).",
            )

        if agent_disable_reason:
            st.caption(agent_disable_reason)

        if approve_clicked and can_send_agent:
            assert pdf_bytes is not None
            st.session_state["agent_send_locked"] = True
            st.session_state["_last_agent_sent_sig"] = current_agent_sig

            token = create_approval_token(
                subject=edited_subject.strip(),
                body=agent_email_body,
                recipients=filtered_recipients,
                is_test=agent_test_mode,
                secret=config.approval_secret,
                draft=current_draft,
                pdf_sha256=agent_pdf_sha,
                selected_departments=resolved_depts,
                selected_years=resolved_years,
            )

            progress_bar = st.progress(0, text="Sending circular...")

            def _on_agent_progress(done: int, total: int) -> None:
                pct = int((done / max(total, 1)) * 100)
                progress_bar.progress(pct, text=f"Sent {done} of {total}")

            try:
                report = send_circular(
                    edited_subject.strip(),
                    agent_email_body,
                    filtered_recipients,
                    token,
                    is_test=agent_test_mode,
                    draft=current_draft,
                    pdf_sha256=agent_pdf_sha,
                    selected_departments=resolved_depts,
                    selected_years=resolved_years,
                    raw_pdf_bytes=pdf_bytes,
                    uploaded_pdf_name=f"{sanitize_filename(edited_subject.strip() or 'circular')}.pdf",
                    is_uploaded=False,
                    source_page="Agent",
                    config=config,
                    progress_callback=_on_agent_progress,
                )
                progress_bar.progress(100, text="Done")
                st.session_state["agent_last_send_report"] = report
                state.pending_send_ready = False
                if report.sent_count > 0:
                    st.toast("Circular approved and sent!")
                else:
                    st.toast("Circular delivery failed — see details.")
                persist_current_session(config.db_path)
                st.rerun()
            except (ApprovalRequiredError, ValueError) as exc:
                st.session_state["agent_send_locked"] = False
                render_banner("error", "Send Failed", str(exc))
            except Exception as exc:  # noqa: BLE001
                st.session_state["agent_send_locked"] = False
                logger.exception("Unexpected error sending circular from Agent")
                render_banner("error", "Email Delivery Error", str(exc))

        if st.session_state.get("agent_last_send_report") is not None:
            _render_delivery_report(st.session_state["agent_last_send_report"])

    persist_current_session(config.db_path)


# ---------------------------------------------------------------------------
# 3. HISTORY PAGE (Dispatch Records + PDF Name/Hash + Audience + Logs)
# ---------------------------------------------------------------------------


def render_history_page(config: AppConfig) -> None:
    """Render History with dispatch metadata, PDF hashes, selected depts/years, and recipient logs."""
    _render_top_bar(config, apply_pending=True, page_key="history")
    render_page_header(
        "History",
        "Inspect every dispatch record, PDF hash, selected departments and years, and recipient logs.",
    )
    _render_missing_asset_warning(config)

    rows = get_send_history(config.db_path, limit=200)
    sent_24h = get_sent_count_last_24h(config.db_path)

    s1, s2 = st.columns(2)
    s1.metric("Total Dispatches", len(rows))
    s2.metric("Recipients Sent (Last 24h)", f"{sent_24h} / {DAILY_RECIPIENT_LIMIT}")
    st.progress(min(1.0, sent_24h / max(DAILY_RECIPIENT_LIMIT, 1)))

    if sent_24h >= DAILY_WARNING_THRESHOLD:
        render_banner(
            "warning",
            "Approaching Daily Limit",
            f"{sent_24h} of {DAILY_RECIPIENT_LIMIT} daily recipients used in the last 24 hours.",
        )

    st.divider()
    if not rows:
        render_banner("info", "No History Yet", "No circular dispatches recorded yet.")
        return

    for row in rows:
        status = row["status"]
        status_icon = "✓ Sent" if status == "sent" else ("⚠ Partial" if status == "partial" else "✕ Failed")
        with st.container(border=True):
            top = st.columns([2.6, 1.8, 1.4, 1.4, 1.3], vertical_alignment="center")
            top[0].markdown(f"**{html.escape(row['subject'])}**")
            top[1].caption(row["timestamp"])
            top[2].write(f"{row['sent_count']} / {row['recipient_count']} • {status_icon}")
            badges = status_chip("Test mode") if row["is_test"] else status_chip("LIVE SEND", accent=True)
            if row.get("is_uploaded"):
                badges = f"{badges} {status_chip('Uploaded')}"
            top[3].markdown(badges, unsafe_allow_html=True)

            with top[4]:
                pdf_file = Path(row["pdf_path"])
                if pdf_file.exists():
                    st.download_button(
                        "Download PDF",
                        data=pdf_file.read_bytes(),
                        file_name=row.get("pdf_name") or pdf_file.name,
                        mime="application/pdf",
                        key=f"hist_pdf_{row['id']}",
                        use_container_width=True,
                    )
                else:
                    st.caption("PDF missing")

            meta_parts: list[str] = []
            if row.get("source_page"):
                meta_parts.append(f"Sent from: {html.escape(str(row['source_page']))}")
            if row.get("pdf_name"):
                meta_parts.append(f"PDF: {html.escape(str(row['pdf_name']))}")
            if row.get("pdf_hash"):
                meta_parts.append(f"SHA-256: {str(row['pdf_hash'])[:16]}...")
            if row.get("departments"):
                meta_parts.append(
                    "Departments: " + ", ".join(html.escape(str(d)) for d in row["departments"])
                )
            if row.get("years"):
                meta_parts.append(
                    "Years: " + ", ".join(html.escape(str(y)) for y in row["years"])
                )
            if meta_parts:
                st.caption(" | ".join(meta_parts))

            with st.expander("Recipient delivery log", expanded=False):
                logs = get_send_recipients_log(config.db_path, row["id"])
                if logs:
                    st.dataframe(
                        [
                            {
                                "Status": "✓ Sent" if l["status"] == "sent" else "✕ Failed",
                                "Email": l["email"],
                                "Error reason": l["error_reason"] or "",
                            }
                            for l in logs
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No recipient rows recorded.")
