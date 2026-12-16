"""Streamlit AppTest and theme CSS regression tests across Dashboard, Agent, and History."""

from __future__ import annotations

import base64
import hashlib
import html
import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from google.genai import types
from streamlit.testing.v1 import AppTest

from agent import build_system_prompt, submit_draft_tool
from circular_pdf import CircularData, render_circular_pdf_bytes
from db import init_db
from ui.theme import build_theme_css
from uploads import parse_mails_upload, validate_uploaded_pdf


@dataclass
class _FakeResponse:
    text: str | None = None
    function_calls: list[types.FunctionCall] | None = None
    candidates: list[Any] | None = None


class _FakeModels:
    def __init__(self, outcomes: list[_FakeResponse]) -> None:
        self._outcomes = list(outcomes)

    def generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> _FakeResponse:
        if not self._outcomes:
            raise AssertionError("No more mocked Gemini responses remaining.")
        return self._outcomes.pop(0)


class _FakeClient:
    def __init__(self, outcomes: list[_FakeResponse]) -> None:
        self.models = _FakeModels(outcomes)


def test_light_and_dark_theme_css_and_icon_protection() -> None:
    light_css = build_theme_css(dark_mode=False)
    dark_css = build_theme_css(dark_mode=True)

    assert "--bg: #F8FAFC;" in light_css
    assert "--bg: #0F172A;" in dark_css

    for css in (light_css, dark_css):
        icon_rule = '[data-testid="stIconMaterial"]'
        typo_rule = "h1, h2, h3, h4, h5, h6, p, li, label, input, textarea, select, button {"
        assert typo_rule in css
        assert icon_rule in css
        assert css.index(icon_rule) > css.index(typo_rule)
        assert 'font-family: "Material Symbols Rounded" !important;' in css
        assert "max-width: 100% !important;" in css
        assert "justify-content: center !important;" in css

    config_toml = (Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml").read_text(
        encoding="utf-8"
    )
    assert 'toolbarMode = "minimal"' in config_toml
    assert "maxUploadSize = 10" in config_toml


def test_no_recipients_page_or_saved_recipient_imports() -> None:
    root = Path(__file__).resolve().parent.parent
    pages_dir = root / "pages"
    page_files = {p.name for p in pages_dir.glob("*.py")}
    assert page_files == {"dashboard_page.py", "agent_page.py", "history_page.py"}

    app_src = (root / "app.py").read_text(encoding="utf-8")
    assert "Recipients" not in app_src
    assert "Dashboard" in app_src
    assert "Agent" in app_src
    assert "History" in app_src

    for py_path in [root / "app.py", root / "agent.py", root / "emailer.py", root / "ui" / "views.py"]:
        src = py_path.read_text(encoding="utf-8")
        for forbidden in ("list_groups", "get_recipients", "add_recipients", "Recipients page"):
            assert forbidden not in src, f"Forbidden reference {forbidden} found in {py_path.name}"


def test_system_prompt_draft_first_and_missing_details_rules() -> None:
    import inspect

    prompt = build_system_prompt(today=date(2026, 12, 11))
    assert "December 11, 2026" in prompt
    assert "11.12.2026" in prompt
    assert "Call `submit_draft(...)` immediately as soon as the purpose/topic of the circular is clear." in prompt
    assert "Further details will be intimated separately." in prompt
    assert "4 January 2027" in prompt
    assert "heading-style" in prompt.lower()
    assert "never invent" in prompt.lower()

    sig_params = list(inspect.signature(submit_draft_tool).parameters.keys())
    assert sig_params == ["subject", "paragraphs", "addressee", "encl", "missing_details"]


def _flatten_widget_order(root: Any) -> list[str]:
    """Return rendered widget keys/markers in exact top-to-bottom order inside a container."""
    order: list[str] = []

    def _walk(node: Any) -> None:
        key = getattr(node, "key", None)
        if key:
            order.append(str(key))
        node_type = getattr(node, "type", "")
        if node_type == "imgs" or type(node).__name__.lower() == "image":
            order.append("__image__")
        children = getattr(node, "children", None)
        if isinstance(children, dict):
            for child in children.values():
                _walk(child)
        elif isinstance(children, (list, tuple)):
            for child in children:
                _walk(child)

    _walk(root)
    return order


def test_agent_direct_send_and_no_cross_page_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ui_flow.db"
    circulars_dir = tmp_path / "circulars"
    init_db(db_path)

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("BREVO_API_KEY", "brevo-dummy-key")
    monkeypatch.setenv("BREVO_SENDER_EMAIL", "sender@gmail.com")
    monkeypatch.setenv("CIRCULAR_DB_PATH", str(db_path))
    monkeypatch.setenv("CIRCULAR_OUTPUT_DIR", str(circulars_dir))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    sent_payloads: list[dict[str, Any]] = []

    class _FakeBrevoResp:
        status_code = 201

        def json(self) -> dict[str, Any]:
            return {"messageId": "<ok@brevo>"}

    def _fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeBrevoResp:
        sent_payloads.append(json)
        return _FakeBrevoResp()

    monkeypatch.setattr("emailer.requests.post", _fake_post)

    draft_subject = "Reopening of Classes - January 2027"
    draft_paragraphs = [
        "All the students are hereby informed that regular classes will reopen on 04-01-2027."
    ]
    fake_client = _FakeClient(
        [
            _FakeResponse(
                function_calls=[
                    types.FunctionCall(
                        id="call-draft",
                        name="submit_draft",
                        args={
                            "subject": draft_subject,
                            "paragraphs": draft_paragraphs,
                            "addressee": "All the Students",
                            "encl": "None",
                            "missing_details": ["venue", "time"],
                        },
                    )
                ]
            ),
            _FakeResponse(text="I have drafted the circular in the preview."),
        ]
    )
    monkeypatch.setattr("agent.genai.Client", lambda api_key: fake_client)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception, f"Dashboard render failed: {at.exception}"

    # Verify mode chip says "Test mode", section is labeled "Send another PDF", and 4 sibling columns exist
    status_md = next(m.value for m in at.markdown if '<div class="ca-status-bar">' in m.value)
    assert "Test mode" in status_md
    assert any("Send another PDF" in m.value for m in at.markdown)
    assert "10 MB per file" in "\n".join(c.value for c in at.caption)
    assert not any(sb.key == "dash_email_col_select" for sb in at.selectbox)
    # Dashboard "Send another PDF" order: PDF -> 3-col mails row (Upload | Depts | Years) -> controls
    assert any(
        any(u.key == "dash_mails_uploader" for u in c0.get("file_uploader"))
        and any("Upload a mails file to see departments" in c.value for c in c1.caption)
        and any("Upload a mails file to see years" in c.value for c in c2.caption)
        for c0, c1, c2 in zip(at.columns, at.columns[1:], at.columns[2:])
    )
    dash_main_order = _flatten_widget_order(at.main)
    assert (
        dash_main_order.index("dash_pdf_uploader")
        < dash_main_order.index("dash_mails_uploader")
        < dash_main_order.index("dash_pdf_subject_input")
        < dash_main_order.index("dash_pdf_message_input")
        < dash_main_order.index("dash_test_mode_checkbox")
        < dash_main_order.index("dash_send_pdf_btn")
    )

    # Switch to Agent page
    at.switch_page("pages/agent_page.py").run()
    assert not at.exception
    assert any("Hello! I'm your Circular Agent." in html.unescape(m.value) for m in at.markdown)
    assert len(at.selectbox) == 0
    # Agent has "Approve and send" and NO "Go to Dashboard to send"
    assert not any(b.key == "go_to_dashboard_send_btn" for b in at.button)
    assert all("Go to Dashboard to send" not in b.label for b in at.button)
    # Before upload: Departments & Years blocks show short hints in sibling columns of the mails row
    assert any(
        any(u.key == "agent_mails_uploader" for u in c0.get("file_uploader"))
        and any("Upload a mails file to see departments" in c.value for c in c1.caption)
        and any("Upload a mails file to see years" in c.value for c in c2.caption)
        for c0, c1, c2 in zip(at.columns, at.columns[1:], at.columns[2:])
    )
    approve_btn = next(b for b in at.button if b.key == "agent_approve_send_btn")
    assert approve_btn.label == "Approve and send"
    assert approve_btn.disabled is True

    # Draft succeeds even with NO uploaded file, but Approve and send stays disabled without selection
    at.chat_input[0].set_value("Circular for classes reopening on 4 January 2027").run()
    assert not at.exception
    assert at.text_input(key="draft_subject_input").value == draft_subject
    assert "Further details will be intimated separately." in at.text_area(key="draft_paragraphs_input").value
    assert len(at.get("image")) >= 1
    assert any("Not included yet: venue, time." in c.value for c in at.caption)
    assert next(b for b in at.button if b.key == "agent_approve_send_btn").disabled is True

    # Load a multi-dept Excel file -> auto-detected, NO Email column picker
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Contact", "Dept", "Year"])  # Auto-detected by @ content even with "Contact" header!
    ws.append(["it1@college.edu", "Information Technology", "1"])
    ws.append(["it3@college.edu", "IT", "3rd"])
    ws.append(["cse1@college.edu", "CSE", "1st"])
    buf = io.BytesIO()
    wb.save(buf)
    parsed = parse_mails_upload(buf.getvalue(), "students.xlsx")
    assert parsed.needs_email_mapping is False

    at.session_state["uploaded_mails_raw"] = ("students.xlsx", buf.getvalue())
    at.session_state["uploaded_mails_parsed"] = parsed
    at.run()
    assert not at.exception
    assert len(at.selectbox) == 0
    assert next(b for b in at.button if b.key == "agent_approve_send_btn").disabled is True

    # Verify 2-column top layout (no mails column beside preview) & exact vertical order inside right column:
    # Preview -> Mails row (Upload | Depts | Years in 3 sibling columns) -> Test mode + Approve & send
    right_col = next(col for col in at.columns if any(t.key == "draft_subject_input" for t in col.text_input))
    right_order = _flatten_widget_order(right_col)
    assert (
        right_order.index("draft_subject_input")
        < right_order.index("__image__")
        < right_order.index("agent_mails_uploader")
        < right_order.index("agent_selected_depts")
        < right_order.index("agent_selected_years")
        < right_order.index("agent_test_mode_checkbox")
        < right_order.index("agent_approve_send_btn")
    )
    assert any(
        any(u.key == "agent_mails_uploader" for u in c0.get("file_uploader"))
        and any(w.key == "agent_selected_depts" for w in c1.multiselect)
        and any(w.key == "agent_selected_years" for w in c2.multiselect)
        for c0, c1, c2 in zip(at.columns, at.columns[1:], at.columns[2:])
    )

    dept_ms = at.multiselect(key="agent_selected_depts")
    year_ms = at.multiselect(key="agent_selected_years")
    assert dept_ms.options == ["All", "CSE", "IT"]
    assert year_ms.options == ["All", "1st year", "3rd year"]

    # Select IT + 1st year -> updates addressee and enables "Approve and send to 1 recipient"
    dept_ms.select("IT")
    year_ms.select("1st year").run()
    assert not at.exception
    assert at.text_input(key="draft_addressee_input").value == "All the 1st year students of the Department of IT"

    approve_btn = next(b for b in at.button if b.key == "agent_approve_send_btn")
    assert approve_btn.disabled is False
    assert approve_btn.label == "Approve and send to 1 recipient"

    # Test mode is ON by default -> clicking sends directly from Agent ONLY to sender@gmail.com
    approve_btn.click().run()
    assert not at.exception
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["to"] == [{"email": "sender@gmail.com"}]
    assert "bcc" not in sent_payloads[0]
    assert next(b for b in at.button if b.key == "agent_approve_send_btn").disabled is True

    # Verify History logged "Sent from: Agent"
    at.switch_page("pages/history_page.py").run()
    assert not at.exception
    assert any("Sent from: Agent" in c.value for c in at.caption)

    # Verify selecting on Agent did NOT carry into Dashboard's selection
    at.switch_page("pages/dashboard_page.py").run()
    assert not at.exception
    assert at.multiselect(key="dash_selected_depts").value == []
    assert at.multiselect(key="dash_selected_years").value == []

    # Back to Agent: switch Test mode OFF and send LIVE to CSE + 1st year only
    at.switch_page("pages/agent_page.py").run()
    assert not at.exception
    at.multiselect(key="agent_selected_depts").set_value(["CSE"])
    at.multiselect(key="agent_selected_years").set_value(["1st year"])
    at.toggle(key="agent_test_mode_checkbox").set_value(False).run()
    assert not at.exception
    assert next(b for b in at.button if b.key == "agent_approve_send_btn").disabled is True
    at.checkbox(key="agent_real_send_confirmed").check().run()

    live_btn = next(b for b in at.button if b.key == "agent_approve_send_btn")
    assert live_btn.disabled is False
    live_btn.click().run()
    assert not at.exception
    assert len(sent_payloads) == 2
    assert sent_payloads[1]["to"] == [{"email": "cse1@college.edu"}]

    # Ensure model NEVER received any uploaded email address
    for call_args in fake_client.models.calls if hasattr(fake_client.models, "calls") else []:
        assert "it1@college.edu" not in str(call_args)
        assert "cse1@college.edu" not in str(call_args)


def test_dashboard_uploaded_pdf_live_mode_chip_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "dash_pdf.db"
    circulars_dir = tmp_path / "circulars"
    circulars_dir.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    valid_pdf_bytes = render_circular_pdf_bytes(
        CircularData(
            subject="Uploaded Fee Notice",
            paragraphs=["All students are informed that examination fees are due on 18-12-2026."],
            issue_date="16.12.2026",
            signatory="REGISTRAR",
            addressee="All the Students",
        )
    )
    expected_sha = hashlib.sha256(valid_pdf_bytes).hexdigest()

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("BREVO_API_KEY", "brevo-dummy-key")
    monkeypatch.setenv("BREVO_SENDER_EMAIL", "sender@gmail.com")
    monkeypatch.setenv("CIRCULAR_DB_PATH", str(db_path))
    monkeypatch.setenv("CIRCULAR_OUTPUT_DIR", str(circulars_dir))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    sent_payloads: list[dict[str, Any]] = []

    class _FakeBrevoResp:
        status_code = 201

        def json(self) -> dict[str, Any]:
            return {"messageId": "<dash-ok@brevo>"}

    def _fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeBrevoResp:
        sent_payloads.append(json)
        return _FakeBrevoResp()

    monkeypatch.setattr("emailer.requests.post", _fake_post)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception

    # Send PDF disabled initially
    assert next(b for b in at.button if b.key == "dash_send_pdf_btn").disabled is True

    # Load validated PDF + mails file into session
    pdf_info = validate_uploaded_pdf(valid_pdf_bytes, "Exam_Fee_2026.pdf")
    raw_mails = b"Email,Department,Year\nit1@edu.in,IT,1st\ncse1@edu.in,CSE,1st\n"
    parsed_mails = parse_mails_upload(raw_mails, "mails.csv")

    at.session_state["dash_pdf_info"] = pdf_info
    at.session_state["dash_pdf_last_sig"] = ("Exam_Fee_2026.pdf", len(valid_pdf_bytes))
    at.session_state["pending_dash_pdf_subject"] = pdf_info.default_subject
    at.session_state["uploaded_mails_raw"] = ("mails.csv", raw_mails)
    at.session_state["uploaded_mails_parsed"] = parsed_mails
    at.run()
    assert not at.exception

    # Select IT department; toggle Test mode OFF -> chip says "LIVE SEND"
    at.multiselect(key="dash_selected_depts").select("IT").run()
    at.toggle(key="dash_test_mode_checkbox").set_value(False).run()
    assert not at.exception
    status_live = next(m.value for m in at.markdown if '<div class="ca-status-bar">' in m.value)
    assert "LIVE SEND" in status_live

    # Send PDF disabled until LIVE SEND confirmation checkbox checked
    assert next(b for b in at.button if b.key == "dash_send_pdf_btn").disabled is True
    at.checkbox(key="dash_real_send_confirmed").check().run()

    dash_send_btn = next(b for b in at.button if b.key == "dash_send_pdf_btn")
    assert dash_send_btn.disabled is False
    assert dash_send_btn.label == "Send PDF to 1 recipient"

    dash_send_btn.click().run()
    assert not at.exception
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["to"] == [{"email": "it1@edu.in"}]
    attached_bytes = base64.b64decode(sent_payloads[0]["attachment"][0]["content"])
    assert hashlib.sha256(attached_bytes).hexdigest() == expected_sha

    dash_md = "\n".join(m.value for m in at.markdown)
    assert "Uploaded" in dash_md
    assert "Exam Fee 2026" in dash_md

    at.switch_page("pages/history_page.py").run()
    assert not at.exception
    hist_text = "\n".join(c.value for c in at.caption)
    assert "Exam_Fee_2026.pdf" in hist_text
    assert expected_sha[:12] in hist_text
    assert "Departments: IT" in hist_text
    assert "Sent from: Dashboard" in hist_text

    # Dashboard selection must NOT change Agent page selection
    at.switch_page("pages/agent_page.py").run()
    assert not at.exception
    assert at.multiselect(key="agent_selected_depts").value == []
