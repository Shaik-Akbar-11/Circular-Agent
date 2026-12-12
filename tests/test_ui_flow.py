"""Streamlit AppTest and theme CSS regression tests for Dashboard + Agent UI."""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from google.genai import types
from streamlit.testing.v1 import AppTest

from agent import build_system_prompt
from db import init_db, parse_csv_emails, record_send
from ui.theme import build_theme_css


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


def test_system_prompt_contains_real_date_and_forbids_body_date_line() -> None:
    import inspect
    from agent import submit_draft_tool

    prompt = build_system_prompt(today=date(2026, 12, 11))
    assert "December 11, 2026" in prompt
    assert "11.12.2026" in prompt
    assert "Do NOT write the `CIRCULAR` title, date line, `To` block, `Copy to` list" in prompt
    assert "Never write or invent a reference number, signatory, or Copy to list" in prompt
    assert "a) Holiday:" in prompt
    assert "b) Event:" in prompt
    assert "c) Deadline:" in prompt
    assert "Rs. 1,260/-" in prompt
    assert "never invent" in prompt.lower()

    sig_params = list(inspect.signature(submit_draft_tool).parameters.keys())
    assert sig_params == ["subject", "paragraphs", "addressee", "encl"]


def test_agent_prompt_shows_preview_and_csv_send_flow(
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

    draft_subject = "Hackathon on Dec 20"
    draft_paragraphs = [
        "All 3rd year IT students are hereby informed that the hackathon begins at 9:00 AM on 20-12-2026 in Seminar Hall."
    ]
    draft_body = draft_paragraphs[0]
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
                            "addressee": "All 3rd Year IT Students",
                            "encl": "None",
                        },
                    )
                ]
            ),
            _FakeResponse(
                text="I have drafted the circular in the preview on the right."
            ),
        ]
    )
    monkeypatch.setattr("agent.genai.Client", lambda api_key: fake_client)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception, f"Dashboard render failed: {at.exception}"
    assert any("No circulars sent yet" in m.value for m in at.markdown)

    at.switch_page("pages/agent_page.py").run()
    assert not at.exception, f"Agent page failed: {at.exception}"
    assert len(at.tabs) == 0  # Clean side-by-side layout, no confusing nested tabs
    assert any("Hello! I'm your Circular Agent." in html.unescape(m.value) for m in at.markdown)

    send_btn = next(b for b in at.button if b.key == "send_circular_btn")
    assert send_btn.disabled is True

    user_prompt = "Draft a hackathon circular for Dec 20 at 9 AM in Seminar Hall"
    at.chat_input[0].set_value(user_prompt).run()
    assert not at.exception, f"Agent turn raised exception: {at.exception}"

    # Preview shows immediately as real PDF image alongside Chat and matches Edit details
    assert at.text_input(key="draft_subject_input").value == draft_subject
    assert at.text_area(key="draft_paragraphs_input").value == draft_body
    assert at.text_input(key="draft_ref_no_input").value == ""
    assert at.text_input(key="draft_encl_input").value == ""
    assert len(at.text_input(key="draft_issue_date_input").value.split(".")) == 3
    assert at.text_input(key="draft_addressee_input").value == "All 3rd Year IT Students"
    assert at.text_input(key="draft_signatory_input").value == "REGISTRAR"
    assert "Guard File." in at.text_area(key="draft_copy_to_input").value
    assert len(at.get("image")) >= 1
    assert not any("PDF Template Asset Warning" in m.value for m in at.markdown)
    assert "Date:" not in at.text_area(key="draft_paragraphs_input").value

    # Send Circular is immediately enabled in Test mode
    assert next(b for b in at.button if b.key == "send_circular_btn").disabled is False

    # User message appears once after rerun and restore
    assert (
        len([m.value for m in at.markdown if "ca-chat-user" in m.value and user_prompt in m.value])
        == 1
    )
    at.run()
    assert not at.exception
    assert (
        len([m.value for m in at.markdown if "ca-chat-user" in m.value and user_prompt in m.value])
        == 1
    )

    at_restored = AppTest.from_file(app_path, default_timeout=20).run()
    at_restored.switch_page("pages/agent_page.py").run()
    assert not at_restored.exception
    assert (
        len(
            [
                m.value
                for m in at_restored.markdown
                if "ca-chat-user" in m.value and user_prompt in m.value
            ]
        )
        == 1
    )
    assert at_restored.text_input(key="draft_subject_input").value == draft_subject

    # Reset via New circular
    new_btn = next(b for b in at_restored.button if b.label == "New circular")
    new_btn.click().run()
    assert not at_restored.exception
    assert at_restored.text_input(key="draft_subject_input").value == ""
    assert next(b for b in at_restored.button if b.key == "send_circular_btn").disabled is True


def test_dashboard_sent_only_and_dark_theme_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "dash.db"
    circulars_dir = tmp_path / "circulars"
    circulars_dir.mkdir(parents=True, exist_ok=True)
    pdf_file = circulars_dir / "sent.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%test\n")

    init_db(db_path)
    record_send(
        db_path,
        subject="Dispatched Exam Notice",
        body="Exams start Monday.",
        recipient_count=1,
        sent_count=1,
        failed_count=0,
        status="sent",
        is_test=True,
        pdf_path=str(pdf_file),
        recipient_results=[{"email": "sender@gmail.com", "status": "sent", "error_reason": None}],
    )
    record_send(
        db_path,
        subject="Failed Dispatch Hidden",
        body="Failed.",
        recipient_count=1,
        sent_count=0,
        failed_count=1,
        status="failed",
        is_test=False,
        pdf_path=str(pdf_file),
        recipient_results=[{"email": "bad@edu.in", "status": "failed", "error_reason": "550"}],
    )

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("BREVO_API_KEY", "brevo-dummy-key")
    monkeypatch.setenv("BREVO_SENDER_EMAIL", "sender@gmail.com")
    monkeypatch.setenv("CIRCULAR_DB_PATH", str(db_path))
    monkeypatch.setenv("CIRCULAR_OUTPUT_DIR", str(circulars_dir))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception

    # Light theme active initially
    assert any("--bg: #F8FAFC;" in m.value for m in at.markdown)
    dash_md = "\n".join(m.value for m in at.markdown)
    assert "Dispatched Exam Notice" in dash_md
    assert "Failed Dispatch Hidden" not in dash_md

    # Toggle Dark theme ON
    at.toggle(key="ui_dark_mode_toggle").set_value(True).run()
    assert not at.exception
    assert any("--bg: #0F172A;" in m.value for m in at.markdown)

    # Switch to Agent and verify CSV parser helper works with mode toggle
    at.switch_page("pages/agent_page.py").run()
    assert not at.exception
    status_md = next(m.value for m in at.markdown if '<div class="ca-status-bar">' in m.value)
    assert "Test Mode" in status_md

    at.checkbox(key="test_mode_checkbox").uncheck().run()
    assert not at.exception
    status_md_live = next(m.value for m in at.markdown if '<div class="ca-status-bar">' in m.value)
    assert "Live Send Mode" in status_md_live

    csv_parsed = parse_csv_emails(b"email\na@edu.in\nb@edu.in\n")
    assert csv_parsed.valid == ["a@edu.in", "b@edu.in"]


def test_excel_recipients_enable_send_button_and_send_to_all_emails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import openpyxl
    from db import parse_recipient_file

    db_path = tmp_path / "excel_send.db"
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
            return {"messageId": "<ui-ok@brevo>"}

    def _fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeBrevoResp:
        sent_payloads.append(json)
        return _FakeBrevoResp()

    monkeypatch.setattr("emailer.requests.post", _fake_post)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Email"])
    ws.append(["student1@college.edu"])
    ws.append(["student2@college.edu"])
    ws.append(["student3@college.edu"])
    buf = io.BytesIO()
    wb.save(buf)
    parsed = parse_recipient_file(buf.getvalue(), "students.xlsx")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    at.switch_page("pages/agent_page.py").run()

    # Populate draft & Excel recipients, turn Test mode OFF
    at.session_state["pending_draft_subject"] = "Exam Circular"
    at.session_state["pending_draft_paragraphs"] = "Dear Students, Exams start Monday."
    at.session_state["pending_draft_addressee"] = "All Students"
    at.session_state["pending_draft_signatory"] = "REGISTRAR"
    at.session_state["csv_recipients"] = parsed.valid
    at.checkbox(key="test_mode_checkbox").uncheck().run()

    assert not at.exception
    send_btn = next(b for b in at.button if b.key == "send_circular_btn")
    assert send_btn.disabled is False
    assert "3 recipient(s)" in send_btn.label

    send_btn.click().run()
    assert not at.exception
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["bcc"] == [
        {"email": "student1@college.edu"},
        {"email": "student2@college.edu"},
        {"email": "student3@college.edu"},
    ]
