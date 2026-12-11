"""Tests for the manual Gemini agent loop with a mocked Gemini client."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types

import agent as agent_module
from agent import (
    MAX_STEPS_PER_TURN,
    AgentAPIError,
    AgentState,
    deserialize_contents,
    resume_agent_with_user_answer,
    run_agent_turn,
    serialize_contents,
)
from config import AppConfig
from db import add_recipients, init_db, record_send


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
        gmail_address="sender@gmail.com",
        gmail_app_password="abcdefghijklmnop",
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


def test_ask_user_pauses_and_resumes_and_submit_draft_updates_preview(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    add_recipients(cfg.db_path, ["s1@edu.in"], group_name="3rd Year IT")

    client = _FakeClient(
        [
            # Step 1: list_groups + ask_user in one turn
            _fc_response(
                ("list_groups", {}, "call-1"),
                ("ask_user", {"question": "What is the time and venue?"}, "call-2"),
            ),
            # Step 2 (after resume): submit_draft
            _fc_response(
                (
                    "submit_draft",
                    {
                        "subject": "Hackathon on Dec 20",
                        "body": "Dear Students,\n\nThe hackathon is at 9 AM in Main Auditorium.",
                    },
                    "call-3",
                )
            ),
            # Step 3: plain-text completion
            _FakeResponse(text="I have created the circular draft in the preview."),
        ]
    )

    state = AgentState()
    res1 = run_agent_turn(
        "Make a circular for 3rd year IT students about the hackathon on Dec 20",
        config=cfg,
        state=state,
        client=client,
    )

    assert res1.status == "needs_user"
    assert res1.question == "What is the time and venue?"
    assert state.pending_tool_state is not None

    # Verify config disables automatic function calling and uses AUTO mode
    first_cfg = client.models.calls[0]["config"]
    assert first_cfg.automatic_function_calling.disable is True
    assert first_cfg.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO

    # Simulate browser refresh serialization round-trip while paused!
    restored_contents = deserialize_contents(serialize_contents(state.contents))
    state.contents = restored_contents

    res2 = resume_agent_with_user_answer(
        "9:00 AM at Main Auditorium",
        config=cfg,
        state=state,
        client=client,
    )

    assert res2.status == "completed"
    assert state.draft_subject == "Hackathon on Dec 20"
    assert "Main Auditorium" in state.draft_body
    assert state.pending_send_ready is False

    # Verify both call-1 and call-2 got FunctionResponses in the resumed turn
    resumed_contents = client.models.calls[1]["contents"]
    tool_reply = resumed_contents[-1]
    assert tool_reply.role == "user"
    resp_names = [p.function_response.name for p in tool_reply.parts]
    resp_ids = [p.function_response.id for p in tool_reply.parts]
    assert resp_names == ["list_groups", "ask_user"]
    assert resp_ids == ["call-1", "call-2"]
    assert tool_reply.parts[1].function_response.response["answer"] == "9:00 AM at Main Auditorium"


def test_max_12_steps_cap_stops_runaway_loop(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    runaway = [_fc_response(("list_groups", {}, f"c-{i}")) for i in range(MAX_STEPS_PER_TURN + 3)]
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
            # submit_draft with empty body raises ValueError inside tool
            _fc_response(("submit_draft", {"subject": "Test", "body": ""}, "c-err")),
            _FakeResponse(text="I encountered an error updating the draft."),
        ]
    )
    state = AgentState()
    res = run_agent_turn("Draft something", config=cfg, state=state, client=client)

    assert res.status == "completed"
    tool_reply = client.models.calls[1]["contents"][-1]
    assert "error" in tool_reply.parts[0].function_response.response


def test_request_send_never_sends_and_enables_approval_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    add_recipients(cfg.db_path, ["a@edu.in"], group_name="Faculty")

    # Ensure send_circular is never called by agent tools
    import emailer

    def _forbid_send(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("send_circular must NEVER be called by request_send!")

    monkeypatch.setattr(emailer, "send_circular", _forbid_send)

    client = _FakeClient(
        [
            _fc_response(("request_send", {"group_names": ["faculty", "Unknown"]}, "c-req")),
            _FakeResponse(text="Please review and click Approve and send."),
        ]
    )
    state = AgentState(draft_subject="Faculty Meet", draft_body="Meeting at 3 PM.")
    state.synced_draft_subject = state.draft_subject
    state.synced_draft_body = state.draft_body

    res = run_agent_turn("Send to Faculty", config=cfg, state=state, client=client)

    assert res.status == "completed"
    assert state.pending_send_ready is True
    assert state.selected_groups == ["Faculty"]
    tool_resp = client.models.calls[1]["contents"][-1].parts[0].function_response.response
    assert tool_resp["preselected_groups"] == ["Faculty"]
    assert tool_resp["unmatched_groups"] == ["Unknown"]


def test_manual_draft_edit_is_sent_with_next_user_message(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    client = _FakeClient([_FakeResponse(text="Noted your edits.")])
    state = AgentState(
        draft_subject="Edited Subject",
        draft_body="Edited Body text.",
        synced_draft_subject="Old Subject",
        synced_draft_body="Old Body text.",
    )

    run_agent_turn("Please shorten it.", config=cfg, state=state, client=client)
    sent_text = client.models.calls[0]["contents"][-1].parts[0].text
    assert "Edited Subject" in sent_text
    assert "Edited Body text." in sent_text
    assert "Please shorten it." in sent_text


def test_gemini_retry_on_429_and_5xx_then_error_banner(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sleeps: list[float] = []

    err_429 = genai_errors.ClientError(429, {"error": {"message": "Quota exceeded"}})
    err_503 = genai_errors.ServerError(503, {"error": {"message": "Unavailable"}})

    # Succeeds on 3rd attempt
    client_ok = _FakeClient([err_429, err_503, _FakeResponse(text="Recovered!")])
    res = run_agent_turn(
        "Hello",
        config=cfg,
        state=AgentState(),
        client=client_ok,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert res.status == "completed"
    assert res.reply_text == "Recovered!"
    assert len(sleeps) == 2

    # Fails all 4 attempts -> raises AgentAPIError cleanly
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


def test_get_recipients_and_get_send_history_tools(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    add_recipients(cfg.db_path, ["student@edu.in"], group_name="3rd Year IT")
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
            _fc_response(
                ("get_recipients", {"group": "missing group"}, "c-rec-miss"),
                ("get_recipients", {"group": "3rd year it"}, "c-rec-hit"),
                ("get_send_history", {"limit": 5}, "c-hist"),
            ),
            _FakeResponse(text="Last send was Past Notice."),
        ]
    )
    res = run_agent_turn("What did we send?", config=cfg, state=AgentState(), client=client)

    assert res.status == "completed"
    parts = client.models.calls[1]["contents"][-1].parts
    miss_resp = parts[0].function_response.response
    hit_resp = parts[1].function_response.response
    hist_resp = parts[2].function_response.response

    assert miss_resp["found"] is False
    assert miss_resp["available_groups"] == ["3rd Year IT"]
    assert hit_resp["found"] is True
    assert hit_resp["emails"] == ["student@edu.in"]
    assert hist_resp["sends"][0]["subject"] == "Past Notice"
