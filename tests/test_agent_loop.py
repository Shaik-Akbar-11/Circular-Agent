"""Tests for the manual Gemini agent loop with a mocked Gemini client."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import io
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types
from pypdf import PdfReader

import agent as agent_module
from agent import (
    MAX_STEPS_PER_TURN,
    MODEL_TOOLS,
    AgentAPIError,
    AgentState,
    build_system_prompt,
    deserialize_contents,
    resume_agent_with_user_answer,
    run_agent_turn,
    serialize_contents,
)
from circular_pdf import CircularData, render_circular_pdf_bytes
from config import AppConfig
from db import init_db, record_send


@dataclass
class _FakeResponse:
    text: str | None = None
    function_calls: list[types.FunctionCall] | None = None
    candidates: list[Any] | None = None


class _FakeModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> Any:
        self.calls.append(
            {
                "model": model,
                "contents": list(contents),
                "config": config,
            }
        )
        if not self._outcomes:
            raise AssertionError("No more fake Gemini responses queued.")
        next_item = self._outcomes.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _FakeModels(outcomes)


def _make_config(tmp_path: Path) -> AppConfig:
    db_path = tmp_path / "agent.db"
    init_db(db_path)
    return AppConfig(
        gemini_api_key="dummy-key",
        gemini_model="gemini-2.5-flash",
        brevo_api_key="brevo-dummy-key",
        sender_email="sender@gmail.com",
        approval_secret="agent-test-secret",
        db_path=db_path,
        circulars_dir=tmp_path / "circulars",
    )


def _fc_response(*calls: tuple[str, dict[str, Any], str | None]) -> _FakeResponse:
    fcs = [
        types.FunctionCall(id=cid, name=name, args=args)
        for name, args, cid in calls
    ]
    return _FakeResponse(function_calls=fcs)


def test_ask_user_when_purpose_unclear_resumes_and_submit_draft_updates_preview(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)

    client = _FakeClient(
        [
            # Step 1: unclear prompt ("make a circular") -> single ask_user call
            _fc_response(
                ("ask_user", {"question": "What topic or announcement is this circular about?"}, "call-1"),
            ),
            # Step 2 (after resume): submit_draft (even if model hallucinates extra keys, code ignores them)
            _fc_response(
                (
                    "submit_draft",
                    {
                        "subject": "Hackathon on Dec 20",
                        "paragraphs": [
                            "All the 3rd year IT students are hereby informed that the Hackathon will be conducted on 20-12-2026 at 9:00 AM in the Main Auditorium."
                        ],
                        "addressee": "All 3rd Year IT Students",
                        "encl": "Event Schedule",
                        "missing_details": [],
                        "ref_no": "FAKE/AI/REF/999",
                        "signatory": "AI INVENTED SIGNATORY",
                        "copy_to": ["AI Invented Copy"],
                    },
                    "call-2",
                )
            ),
            _FakeResponse(text="I have created the circular draft in the preview."),
        ]
    )

    state = AgentState()
    res1 = run_agent_turn(
        "Make a circular",
        config=cfg,
        state=state,
        client=client,
    )

    assert res1.status == "needs_user"
    assert res1.question == "What topic or announcement is this circular about?"
    assert state.pending_tool_state is not None

    first_cfg = client.models.calls[0]["config"]
    assert first_cfg.automatic_function_calling.disable is True
    assert first_cfg.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO

    restored_contents = deserialize_contents(serialize_contents(state.contents))
    state.contents = restored_contents

    res2 = resume_agent_with_user_answer(
        "Hackathon for 3rd year IT on 20 Dec 2026 at 9 AM in Main Auditorium",
        config=cfg,
        state=state,
        client=client,
    )

    assert res2.status == "completed"
    assert state.draft_subject == "Hackathon on Dec 20"
    assert "Main Auditorium" in state.draft_body
    assert state.draft_signatory == "REGISTRAR"
    assert len(state.draft_copy_to) == 8
    assert "AI Invented Copy" not in state.draft_copy_to
    assert state.draft_ref_no == ""
    assert state.draft_encl == "Event Schedule"
    assert state.draft_missing_details == []
    assert state.pending_send_ready is False


def test_classes_reopen_auto_drafts_without_questions_and_heading_prompt_strips_headings(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)

    # (a) Partial prompt: classes reopen on 4 January 2027 -> immediate draft, NO ask_user
    client_partial = _FakeClient(
        [
            _fc_response(
                (
                    "submit_draft",
                    {
                        "subject": "Reopening of Classes - January 2027",
                        "paragraphs": [
                            "All the students are hereby informed that regular classes will reopen on 04-01-2027."
                        ],
                        "addressee": "All the Students",
                        "encl": "None",
                        "missing_details": ["time", "venue"],
                    },
                    "c-reopen",
                )
            ),
            _FakeResponse(text="Draft created with reopening date 04-01-2027."),
        ]
    )
    state_a = AgentState()
    res_a = run_agent_turn(
        "Circular for classes reopening on 4 January 2027",
        config=cfg,
        state=state_a,
        client=client_partial,
    )
    assert res_a.status == "completed"
    assert state_a.pending_question is None
    assert "2027" in state_a.draft_body
    assert "Further details will be intimated separately." in state_a.draft_body
    assert state_a.draft_missing_details == ["time", "venue"]

    pdf_a = render_circular_pdf_bytes(
        CircularData(
            subject=state_a.draft_subject,
            paragraphs=state_a.draft_paragraphs,
            ref_no=state_a.draft_ref_no,
            issue_date=state_a.draft_issue_date,
            signatory=state_a.draft_signatory,
            addressee=state_a.draft_addressee,
            encl=state_a.draft_encl,
            copy_to=state_a.draft_copy_to,
        )
    )
    text_a = PdfReader(io.BytesIO(pdf_a)).pages[0].extract_text()
    assert "Further details will be intimated separately." in text_a
    assert "Not included yet" not in text_a
    assert "Encl" not in text_a

    # (b) Heading-style prompt -> headings never appear inside PDF text
    client_headings = _FakeClient(
        [
            _fc_response(
                (
                    "submit_draft",
                    {
                        "subject": "Annual Technical Symposium",
                        "paragraphs": [
                            "All the 3rd year students of the Departments of IT and CSE are hereby informed that the Annual Technical Symposium will be held on 20-02-2027 at 9:30 AM in Main Auditorium.",
                            "Participants must carry their college identity cards and complete registration on or before 15-02-2027.",
                        ],
                        "addressee": "All the 3rd year students of the Departments of IT and CSE",
                        "encl": "",
                        "missing_details": [],
                    },
                    "c-head",
                ),
                ("request_send", {"departments": ["IT", "CSE"], "years": ["3rd year"]}, "c-sel"),
            ),
            _FakeResponse(text="Symposium draft ready."),
        ]
    )
    state_b = AgentState()
    res_b = run_agent_turn(
        (
            "Circular Subject: Annual Technical Symposium\n"
            "Department: IT and CSE\nYear: 3rd year\n"
            "Date of Event: 20-02-2027\nTime: 9:30 AM\nVenue: Main Auditorium\n"
            "Instructions: 1. Carry ID cards.\nLast Date: 15-02-2027\nAuthorized Signatory: Principal"
        ),
        config=cfg,
        state=state_b,
        client=client_headings,
    )
    assert res_b.status == "completed"
    assert state_b.selected_departments == ["IT", "CSE"]
    assert state_b.selected_years == ["3rd year"]
    assert state_b.draft_signatory == "REGISTRAR"

    pdf_b = render_circular_pdf_bytes(
        CircularData(
            subject=state_b.draft_subject,
            paragraphs=state_b.draft_paragraphs,
            issue_date=state_b.draft_issue_date,
            signatory=state_b.draft_signatory,
            addressee=state_b.draft_addressee,
            copy_to=state_b.draft_copy_to,
        )
    )
    text_b = PdfReader(io.BytesIO(pdf_b)).pages[0].extract_text()
    for heading_tok in ("Date of Event:", "Instructions:", "Authorized Signatory:", "Last Date:"):
        assert heading_tok not in text_b


def test_max_12_steps_cap_stops_runaway_loop(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    runaway = [_fc_response(("get_send_history", {"limit": 1}, f"c-{i}")) for i in range(MAX_STEPS_PER_TURN + 3)]
    client = _FakeClient(runaway)
    state = AgentState()

    res = run_agent_turn("Loop forever", config=cfg, state=state, client=client)

    assert res.status == "max_steps_reached"
    assert res.steps_executed == MAX_STEPS_PER_TURN
    assert len(client.models.calls) == MAX_STEPS_PER_TURN


def test_tool_exception_returned_as_error_function_response(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    client = _FakeClient(
        [
            _fc_response(("submit_draft", {"subject": "Test", "paragraphs": []}, "c-err")),
            _FakeResponse(text="I encountered an error updating the draft."),
        ]
    )
    state = AgentState()
    res = run_agent_turn("Draft something", config=cfg, state=state, client=client)

    assert res.status == "completed"
    tool_reply = client.models.calls[1]["contents"][-1]
    assert "error" in tool_reply.parts[0].function_response.response


def test_request_send_preselects_departments_and_years_without_sending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)

    import emailer

    def _forbid_send(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("send_circular must NEVER be called by request_send!")

    monkeypatch.setattr(emailer, "send_circular", _forbid_send)

    client = _FakeClient(
        [
            _fc_response(
                (
                    "request_send",
                    {"departments": ["Information Technology", "CSE"], "years": ["3rd"]},
                    "c-req",
                )
            ),
            _FakeResponse(text="Selected IT and CSE 3rd year in UI."),
        ]
    )
    state = AgentState(draft_subject="Faculty Meet", draft_body="Meeting at 3 PM.")
    state.synced_draft_subject = state.draft_subject
    state.synced_draft_body = state.draft_body
    state.synced_draft_snapshot = state.draft_snapshot()

    res = run_agent_turn("Prepare send for IT and CSE 3rd year", config=cfg, state=state, client=client)

    assert res.status == "completed"
    assert state.pending_send_ready is True
    assert state.selected_departments == ["IT", "CSE"]
    assert state.selected_years == ["3rd year"]


def test_manual_draft_edit_is_sent_with_next_user_message(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    state = AgentState(
        draft_subject="Original Subject",
        draft_body="Original body.",
        draft_paragraphs=["Original body."],
        synced_draft_subject="Original Subject",
        synced_draft_body="Original body.",
    )
    state.synced_draft_snapshot = state.draft_snapshot()
    state.draft_subject = "Edited Subject by Human"
    state.draft_body = "Edited body at 4 PM."
    state.draft_paragraphs = ["Edited body at 4 PM."]

    client = _FakeClient([_FakeResponse(text="Got your edited draft.")])
    res = run_agent_turn("Make paragraph 2 shorter", config=cfg, state=state, client=client)

    assert res.status == "completed"
    sent_contents = client.models.calls[0]["contents"]
    sent_text = sent_contents[-1].parts[0].text
    assert "Edited Subject by Human" in sent_text
    assert "Edited body at 4 PM." in sent_text
    assert "Make paragraph 2 shorter" in sent_text


def test_gemini_retry_on_429_and_5xx_then_error_banner(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sleeps: list[float] = []

    err_429 = genai_errors.ClientError(429, {"error": {"message": "Rate limited"}})
    err_503 = genai_errors.ServerError(503, {"error": {"message": "Backend unavailable"}})

    client_ok = _FakeClient([err_429, err_503, _FakeResponse(text="Recovered ok.")])
    res_ok = run_agent_turn(
        "Hello",
        config=cfg,
        state=AgentState(),
        client=client_ok,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert res_ok.status == "completed"
    assert len(sleeps) == 2

    sleeps.clear()
    client_fail = _FakeClient([err_429, err_503, err_503, err_503])
    with pytest.raises(AgentAPIError) as exc_info:
        run_agent_turn(
            "Hello",
            config=cfg,
            state=AgentState(),
            client=client_fail,
            sleep_fn=lambda s: sleeps.append(s),
        )
    assert "429" in str(exc_info.value) or "503" in str(exc_info.value)
    assert len(sleeps) == 3
    assert "dummy-key" not in str(exc_info.value)


def test_no_saved_group_tools_and_history_tool_works(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    tool_names = {t.__name__ for t in MODEL_TOOLS}
    assert tool_names == {"ask_user", "submit_draft", "request_send", "get_send_history"}
    assert "list_groups" not in tool_names
    assert "get_recipients" not in tool_names

    record_send(
        cfg.db_path,
        subject="Past Notice",
        body="Body",
        recipient_count=1,
        sent_count=1,
        failed_count=0,
        status="sent",
        is_test=False,
        pdf_path="circulars/past.pdf",
        recipient_results=[{"email": "student@edu.in", "status": "sent", "error_reason": None}],
    )

    client = _FakeClient(
        [
            _fc_response(("get_send_history", {"limit": 5}, "c-hist")),
            _FakeResponse(text="Last send was Past Notice."),
        ]
    )
    res = run_agent_turn("What did we send?", config=cfg, state=AgentState(), client=client)

    assert res.status == "completed"
    parts = client.models.calls[1]["contents"][-1].parts
    hist_resp = parts[0].function_response.response
    assert hist_resp["sends"][0]["subject"] == "Past Notice"


def test_three_occasions_share_fixed_template_with_different_matter(
    tmp_path: Path,
) -> None:
    import re

    cfg = _make_config(tmp_path)
    occasions = [
        (
            "Christmas Holiday Notice",
            ["All the staff members and students are hereby informed that the University will remain closed on 25-12-2026 on account of Christmas."],
            "All the Staff members and Students",
        ),
        (
            "Annual IT Hackathon",
            ["All the third year IT students are hereby informed that a Hackathon will be held on 20-12-2026 at 9:00 AM in Seminar Hall, Block A."],
            "All the 3rd Year IT Students",
        ),
        (
            "Semester Examination Fee",
            ["All the students are hereby informed that the last date for payment of examination fee of Rs. 1,260/- is 18-12-2026."],
            "All the Students",
        ),
    ]

    extracted_pages: list[str] = []
    today_dotted = date.today().strftime("%d.%m.%Y")

    for subj, paras, addr in occasions:
        client = _FakeClient(
            [
                _fc_response(
                    (
                        "submit_draft",
                        {
                            "subject": subj,
                            "paragraphs": paras,
                            "addressee": addr,
                            "encl": "None",
                        },
                        "c-occ",
                    )
                ),
                _FakeResponse(text="Draft ready."),
            ]
        )
        state = AgentState()
        res = run_agent_turn(f"Draft {subj}", config=cfg, state=state, client=client)
        assert res.status == "completed"

        joined = "\n".join(state.draft_paragraphs)
        assert "Date:" not in joined
        assert "Copy to" not in joined
        assert "REGISTRAR" not in joined
        assert not re.search(r"(?m)^To\s*$", joined)

        data = CircularData(
            subject=state.draft_subject,
            paragraphs=state.draft_paragraphs,
            ref_no=state.draft_ref_no,
            issue_date=state.draft_issue_date,
            signatory=state.draft_signatory,
            addressee=state.draft_addressee,
            encl=state.draft_encl,
            copy_to=state.draft_copy_to,
        )
        pdf_bytes = render_circular_pdf_bytes(data)
        assert pdf_bytes.startswith(b"%PDF-")

        page_text = PdfReader(io.BytesIO(pdf_bytes)).pages[0].extract_text()
        assert "ADITYA UNIVERSITY" in page_text
        assert "CIRCULAR" in page_text
        assert "REGISTRAR" in page_text
        assert "Copy to" in page_text
        assert f"Date: {today_dotted}" in page_text
        assert "No." not in page_text
        assert addr in page_text
        extracted_pages.append(page_text)

    assert "Christmas" in extracted_pages[0] and "Christmas" not in extracted_pages[1]
    assert "Hackathon" in extracted_pages[1] and "Hackathon" not in extracted_pages[2]
    assert "Rs. 1,260/-" in extracted_pages[2] and "Rs. 1,260/-" not in extracted_pages[0]
