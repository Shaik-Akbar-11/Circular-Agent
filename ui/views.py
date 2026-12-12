"""Simple, clear Dashboard and Agent views for Circular Agent."""

from __future__ import annotations

import html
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
from config import AppConfig
from db import (
    clear_session_state,
    get_send_history,
    get_send_recipients_log,
    get_sent_count_last_24h,
    load_session_state,
    parse_recipient_file,
    save_session_state,
)
from emailer import ApprovalRequiredError, SendReport, create_approval_token, send_circular
from pdf import render_circular_pdf_bytes
from ui.theme import (
    inject_theme,
    render_banner,
    render_chat_message,
    render_page_header,
    render_paper_preview,
    render_question_card,
    render_top_status_bar,
    status_chip,
)

logger = logging.getLogger(__name__)

DAILY_RECIPIENT_LIMIT = 300
DAILY_WARNING_THRESHOLD = 250
DASHBOARD_PAGE_SIZE = 10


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
    """Save active agent, draft, and mode state to SQLite."""
    state: AgentState = st.session_state["agent_state"]
    test_mode = st.session_state.get(
        "test_mode_checkbox",
        st.session_state.get("_saved_test_mode", True),
    )
    st.session_state["_saved_test_mode"] = bool(test_mode)

    save_session_state(
        db_path,
        {
            "messages": serialize_contents(state.contents),
            "display_messages": st.session_state.get("display_messages", []),
            "draft_subject": state.draft_subject,
            "draft_body": state.draft_body,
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
    if saved:
        contents = deserialize_contents(saved.get("messages", []))
        draft_subject = saved.get("draft_subject", "")
        draft_body = saved.get("draft_body", "")
        display_msgs = _dedupe_display_messages(saved.get("display_messages", []))
        truly_restored = bool(display_msgs or draft_subject.strip() or draft_body.strip())

        agent_state = AgentState(
            contents=contents,
            draft_subject=draft_subject,
            draft_body=draft_body,
            synced_draft_subject=draft_subject,
            synced_draft_body=draft_body,
            selected_groups=[],
            pending_send_ready=saved.get("pending_send_ready", False),
            pending_question=saved.get("pending_question"),
            pending_tool_state=saved.get("pending_tool_state"),
        )
        st.session_state["agent_state"] = agent_state
        st.session_state["display_messages"] = display_msgs
        st.session_state["pending_draft_subject"] = draft_subject
        st.session_state["pending_draft_body"] = draft_body
        st.session_state["pending_test_mode"] = bool(saved.get("test_mode", True))
        st.session_state["_saved_test_mode"] = bool(saved.get("test_mode", True))
    else:
        st.session_state["agent_state"] = AgentState()
        st.session_state["display_messages"] = []
        st.session_state["pending_draft_subject"] = ""
        st.session_state["pending_draft_body"] = ""
        st.session_state["pending_test_mode"] = True
        st.session_state["_saved_test_mode"] = True

    st.session_state.setdefault("dark_mode", False)
    st.session_state.setdefault("ui_dark_mode_toggle", False)
    st.session_state.setdefault("csv_recipients", [])
    st.session_state.setdefault("csv_invalid", [])
    st.session_state.setdefault("csv_duplicates", 0)
    st.session_state.setdefault("_last_uploaded_file_sig", None)
    st.session_state.setdefault("_last_sent_sig", None)
    st.session_state["api_error"] = None
    st.session_state["last_send_report"] = None
    st.session_state["last_turn_logs"] = []
    st.session_state["send_locked"] = False
    st.session_state["pending_real_send_confirmed"] = False
    st.session_state["pending_submission"] = None
    st.session_state["processed_submission_ids"] = set()
    st.session_state["_just_restored_session"] = truly_restored
    st.session_state["_session_initialized"] = True


def reset_session(config: AppConfig) -> None:
    """Clear current circular session from memory and SQLite."""
    clear_session_state(config.db_path)
    st.session_state["agent_state"] = AgentState()
    st.session_state["display_messages"] = []
    st.session_state["pending_draft_subject"] = ""
    st.session_state["pending_draft_body"] = ""
    st.session_state["pending_test_mode"] = True
    st.session_state["_saved_test_mode"] = True
    st.session_state["pending_real_send_confirmed"] = False
    st.session_state["csv_recipients"] = []
    st.session_state["csv_invalid"] = []
    st.session_state["csv_duplicates"] = 0
    st.session_state["_last_uploaded_file_sig"] = None
    st.session_state["_last_sent_sig"] = None
    st.session_state["api_error"] = None
    st.session_state["last_send_report"] = None
    st.session_state["last_turn_logs"] = []
    st.session_state["send_locked"] = False
    st.session_state["pending_submission"] = None
    st.session_state["processed_submission_ids"] = set()
    st.session_state["_just_restored_session"] = False


def apply_pending_widget_state() -> None:
    """Apply queued widget updates before any widget on the page is instantiated."""
    state: AgentState = st.session_state["agent_state"]
    pending_map = (
        ("pending_draft_subject", "draft_subject_input"),
        ("pending_draft_body", "draft_body_input"),
        ("pending_test_mode", "test_mode_checkbox"),
        ("pending_real_send_confirmed", "real_send_confirmed"),
    )
    for pending_key, widget_key in pending_map:
        if pending_key in st.session_state:
            st.session_state[widget_key] = st.session_state.pop(pending_key)

    if "draft_subject_input" not in st.session_state:
        st.session_state["draft_subject_input"] = state.draft_subject
    if "draft_body_input" not in st.session_state:
        st.session_state["draft_body_input"] = state.draft_body
    if "test_mode_checkbox" not in st.session_state:
        st.session_state["test_mode_checkbox"] = st.session_state.get("_saved_test_mode", True)


def _sync_widgets_from_agent_state() -> None:
    """Queue widget updates from AgentState for the next rerun."""
    state: AgentState = st.session_state["agent_state"]
    st.session_state["pending_draft_subject"] = state.draft_subject
    st.session_state["pending_draft_body"] = state.draft_body
    if state.draft_subject.strip() and state.draft_body.strip():
        st.session_state["send_locked"] = False
        st.session_state["pending_real_send_confirmed"] = False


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


def _render_top_bar(config: AppConfig, *, apply_pending: bool = False) -> None:
    if apply_pending:
        apply_pending_widget_state()
    test_mode = bool(
        st.session_state.get(
            "test_mode_checkbox",
            st.session_state.get("_saved_test_mode", True),
        )
    )
    dark_mode = bool(
        st.session_state.get(
            "ui_dark_mode_toggle",
            st.session_state.get("dark_mode", False),
        )
    )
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


# ---------------------------------------------------------------------------
# 1. DASHBOARD PAGE
# ---------------------------------------------------------------------------


def render_dashboard_page(config: AppConfig) -> None:
    """Render the Dashboard showing successfully dispatched circulars."""
    _render_top_bar(config)
    head_col, cta_col = st.columns([4, 1], vertical_alignment="center")
    with head_col:
        render_page_header(
            "Dashboard",
            "Monitor your successfully dispatched circulars in one place.",
        )
    with cta_col:
        if st.button(
            "Create New Circular",
            type="primary",
            key="dash_create_top_btn",
            use_container_width=True,
        ):
            st.switch_page("pages/agent_page.py")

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
            cols = st.columns([3, 2, 1, 1, 2], vertical_alignment="center")
            cols[0].markdown(f"**{html.escape(row['subject'])}**")
            cols[1].caption(row["timestamp"])
            cols[2].write(f"{row['sent_count']} / {row['recipient_count']} sent")
            cols[3].markdown(
                status_chip("Test") if row["is_test"] else status_chip("Live", accent=True),
                unsafe_allow_html=True,
            )
            with cols[4]:
                b1, b2 = st.columns(2)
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
                            type="primary",
                            key=f"dash_pdf_{row['id']}",
                            use_container_width=True,
                        )
                    else:
                        st.caption("No PDF")

        if st.session_state.get("dash_selected_id") == row["id"]:
            with st.container(border=True):
                render_paper_preview(
                    subject=row["subject"],
                    body=row["body"],
                    date_str=row["timestamp"][:10],
                )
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
# 2. AGENT PAGE (Prompt -> Instant Preview -> CSV Upload -> Send)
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


def _render_delivery_report(report: SendReport) -> None:
    mode_label = "Test Send" if report.is_test else "Live Send"
    if report.status == "sent":
        render_banner(
            "success",
            f"{mode_label} Sent",
            f"{report.sent_count}/{report.recipient_count} accepted by Brevo. "
            "Check the Dashboard to view it.",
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


def render_agent_page(config: AppConfig) -> None:
    """Render simple side-by-side Agent: Chat on left, Preview + CSV Upload + Send on right."""
    state: AgentState = st.session_state["agent_state"]

    _render_top_bar(config, apply_pending=True)
    if st.session_state.pop("_just_restored_session", False):
        st.toast("Restored your previous circular.")

    render_page_header(
        "Circular Agent",
        "Type a request on the left to draft a circular, upload your Excel, CSV, or TXT file on the right, and click Send.",
    )

    if st.session_state.get("api_error"):
        render_banner(
            "error",
            "Gemini API Error",
            f"{st.session_state['api_error']} Please try again.",
        )

    chat_col, preview_col = st.columns([1, 1], gap="large")

    # ---------------- LEFT: CHAT ----------------
    with chat_col:
        h_left, h_clear = st.columns([3, 1], vertical_alignment="center")
        with h_left:
            st.markdown("### 1. Chat with Agent")
        with h_clear:
            if st.button("Clear chat", key="clear_conv_btn", use_container_width=True):
                reset_session(config)
                st.rerun()

        display_msgs = st.session_state.get("display_messages", [])
        if not display_msgs:
            render_chat_message(
                "assistant",
                "Hello! I'm your Circular Agent. Tell me what circular you want to create, "
                "and I'll draft it in the preview on the right.",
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
                    placeholder="Provide the missing details here...",
                )
                st.form_submit_button("Submit answer", on_click=_on_answer_submit)
            if st.session_state.pop("empty_answer_warning", False):
                render_banner("warning", "Missing Answer", "Please enter your answer first.")

        prompt_text = st.chat_input(
            "e.g. Create a circular for 3rd year IT students about the hackathon on Dec 20...",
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

    # ---------------- RIGHT: PREVIEW + FILE UPLOAD + SEND ----------------
    with preview_col:
        st.markdown("### 2. Preview, Upload Recipients & Send")

        with st.expander("Edit Subject & Body", expanded=False):
            edited_subject = st.text_input(
                "Subject",
                key="draft_subject_input",
                placeholder="Circular subject...",
            )
            edited_body = st.text_area(
                "Body",
                key="draft_body_input",
                height=220,
                placeholder="Circular body...",
            )
        state.draft_subject = edited_subject
        state.draft_body = edited_body
        has_draft = bool(edited_subject.strip() and edited_body.strip())

        render_paper_preview(edited_subject, edited_body)

        if has_draft:
            pdf_bytes = render_circular_pdf_bytes(subject=edited_subject, body=edited_body)
            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name="circular_preview.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "Upload recipients file (Excel .xlsx, CSV .csv, or TXT .txt)",
                type=["xlsx", "xlsm", "csv", "txt"],
                key="csv_recipients_uploader",
            )
            if uploaded_file is not None:
                file_sig = (uploaded_file.name, len(uploaded_file.getvalue()))
                try:
                    parsed_file = parse_recipient_file(
                        uploaded_file.getvalue(), uploaded_file.name
                    )
                    st.session_state["csv_recipients"] = parsed_file.valid
                    st.session_state["csv_invalid"] = parsed_file.invalid
                    st.session_state["csv_duplicates"] = parsed_file.duplicate_count
                    if file_sig != st.session_state.get("_last_uploaded_file_sig"):
                        st.session_state["_last_uploaded_file_sig"] = file_sig
                        st.session_state["send_locked"] = False
                        if parsed_file.valid:
                            st.session_state["pending_test_mode"] = False
                            st.rerun()
                except ValueError as exc:
                    st.session_state["csv_recipients"] = []
                    st.session_state["csv_invalid"] = []
                    st.session_state["csv_duplicates"] = 0
                    render_banner("error", "Invalid File", str(exc))
            elif st.session_state.get("_last_uploaded_file_sig") is not None:
                st.session_state["csv_recipients"] = []
                st.session_state["csv_invalid"] = []
                st.session_state["csv_duplicates"] = 0
                st.session_state["_last_uploaded_file_sig"] = None

            csv_recipients: list[str] = st.session_state.get("csv_recipients", [])
            csv_invalid: list[str] = st.session_state.get("csv_invalid", [])

            if csv_recipients:
                st.caption(f"✓ {len(csv_recipients)} valid email(s) ready from file.")
                with st.expander(f"View {len(csv_recipients)} recipient email(s)", expanded=False):
                    st.text("\n".join(csv_recipients))
            else:
                st.caption("Upload an Excel (.xlsx), CSV (.csv), or TXT (.txt) file containing recipient emails.")

            if csv_invalid:
                st.caption(f"Ignored {len(csv_invalid)} non-email/invalid cell(s).")

            test_mode = st.checkbox(
                f"Test mode (send only to {config.sender_email})",
                key="test_mode_checkbox",
            )

            sent_24h = get_sent_count_last_24h(config.db_path)
            planned = 1 if test_mode else len(csv_recipients)
            if sent_24h + planned >= DAILY_WARNING_THRESHOLD:
                render_banner(
                    "warning",
                    "Daily Limit Warning",
                    f"24h total will reach {sent_24h + planned} (Brevo free tier limit is {DAILY_RECIPIENT_LIMIT} emails/day).",
                )

            current_sig = (edited_subject, edited_body, tuple(csv_recipients), test_mode)
            if st.session_state.get("send_locked") and current_sig != st.session_state.get("_last_sent_sig"):
                st.session_state["send_locked"] = False

            disable_reason: str | None = None
            if not has_draft:
                disable_reason = "Send a prompt in Chat first to generate a draft."
            elif st.session_state.get("send_locked", False):
                disable_reason = "Already sent — edit the draft, upload a new file, or click New circular."
            elif not test_mode and len(csv_recipients) == 0:
                disable_reason = "Upload an Excel (.xlsx), CSV (.csv), or TXT (.txt) file with valid emails (or enable Test mode)."

            can_send = disable_reason is None
            btn_label = (
                "Send Test Circular"
                if test_mode
                else f"Send Circular to {len(csv_recipients)} recipient(s)"
                if csv_recipients
                else "Send Circular"
            )
            send_clicked = st.button(
                btn_label,
                type="primary",
                disabled=not can_send,
                use_container_width=True,
                key="send_circular_btn",
            )
            if disable_reason:
                st.caption(disable_reason)

            if send_clicked and can_send:
                st.session_state["send_locked"] = True
                st.session_state["_last_sent_sig"] = current_sig
                persist_current_session(config.db_path)

                approval_token = create_approval_token(
                    subject=edited_subject,
                    body=edited_body,
                    recipients=csv_recipients,
                    is_test=test_mode,
                    secret=config.approval_secret,
                )

                progress_bar = st.progress(0, text="Sending circular...")

                def _on_progress(done: int, total: int) -> None:
                    pct = int((done / max(total, 1)) * 100)
                    progress_bar.progress(pct, text=f"Sent {done} of {total}")

                try:
                    report = send_circular(
                        edited_subject,
                        edited_body,
                        csv_recipients,
                        approval_token,
                        is_test=test_mode,
                        config=config,
                        progress_callback=_on_progress,
                    )
                    progress_bar.progress(100, text="Done")
                    st.session_state["last_send_report"] = report
                    if report.sent_count > 0:
                        st.toast("Circular sent!")
                    else:
                        st.toast("Delivery failed — see error details.")
                except (ApprovalRequiredError, ValueError) as exc:
                    st.session_state["send_locked"] = False
                    render_banner("error", "Send Failed", str(exc))
                except Exception as exc:
                    st.session_state["send_locked"] = False
                    logger.exception("Unexpected error during circular send")
                    render_banner("error", "Email Delivery Error", str(exc))

            if st.session_state.get("last_send_report") is not None:
                _render_delivery_report(st.session_state["last_send_report"])

    persist_current_session(config.db_path)
