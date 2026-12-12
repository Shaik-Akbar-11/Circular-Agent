"""Tests for SQLite CRUD, 24-hour recipient counter, and session persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config import ConfigError, load_config
from db import (
    add_recipients,
    clear_session_state,
    consume_token,
    create_group,
    delete_group,
    delete_recipient,
    get_group_recipients,
    get_recipients_for_groups,
    get_send_history,
    get_send_recipients_log,
    get_sent_count_last_24h,
    get_total_recipient_count,
    init_db,
    list_groups,
    list_recipients,
    load_session_state,
    record_send,
    rename_group,
    save_session_state,
    update_recipient_email,
)


def test_config_validation_brevo_and_gmail_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "")
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-secret-123")
    monkeypatch.setenv("BREVO_SENDER_EMAIL", "Sender@College.EDU")
    monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
    monkeypatch.delenv("APPROVAL_SECRET", raising=False)

    cfg = load_config(load_dotenv_file=False)
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.sender_email == "sender@college.edu"
    assert cfg.gmail_address == "sender@college.edu"
    assert cfg.brevo_api_key == "xkeysib-secret-123"
    assert len(cfg.approval_secret) >= 32
    assert "test-key" not in repr(cfg)
    assert "xkeysib-secret-123" not in repr(cfg)

    # Falls back to GMAIL_ADDRESS if BREVO_SENDER_EMAIL is omitted
    monkeypatch.delenv("BREVO_SENDER_EMAIL", raising=False)
    monkeypatch.setenv("GMAIL_ADDRESS", "LegacySender@Gmail.com")
    cfg_fallback = load_config(load_dotenv_file=False)
    assert cfg_fallback.sender_email == "legacysender@gmail.com"


def test_config_missing_or_invalid_brevo_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("BREVO_API_KEY", raising=False)
    monkeypatch.setenv("BREVO_SENDER_EMAIL", "bad-email")

    with pytest.raises(ConfigError) as exc_info:
        load_config(load_dotenv_file=False)
    msg = str(exc_info.value)
    assert "GEMINI_API_KEY" in msg
    assert "BREVO_API_KEY" in msg
    assert "BREVO_SENDER_EMAIL" in msg
    assert "GMAIL_APP_PASSWORD" not in msg


def test_group_and_recipient_crud(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)

    gid = create_group(db_path, "3rd Year IT")
    with pytest.raises(ValueError):
        create_group(db_path, "3rd year it")

    res = add_recipients(
        db_path,
        ["A@edu.in", "b@edu.in", "a@edu.in", "bad-email"],
        group_name="3rd year it",
    )
    assert res["valid_count"] == 2
    assert res["added_count"] == 2
    assert res["duplicate_count"] == 1
    assert res["invalid"] == ["bad-email"]
    assert res["group_name"] == "3rd Year IT"

    canonical, emails = get_group_recipients(db_path, "3RD YEAR IT")
    assert canonical == "3rd Year IT"
    assert emails == ["a@edu.in", "b@edu.in"]

    groups = list_groups(db_path)
    assert len(groups) == 1
    assert groups[0]["member_count"] == 2

    rename_group(db_path, gid, "IT-3")
    assert get_recipients_for_groups(db_path, ["it-3"]) == ["a@edu.in", "b@edu.in"]

    recs = list_recipients(db_path, search="a@")
    assert len(recs) == 1
    update_recipient_email(db_path, recs[0]["id"], "A_NEW@edu.in")
    assert get_total_recipient_count(db_path) == 2
    assert get_recipients_for_groups(db_path, ["IT-3"]) == ["a_new@edu.in", "b@edu.in"]

    # Merging into an existing email preserves membership without duplicates
    recs_all = list_recipients(db_path)
    a_id = next(r["id"] for r in recs_all if r["email"] == "a_new@edu.in")
    update_recipient_email(db_path, a_id, "b@edu.in")
    assert get_total_recipient_count(db_path) == 1

    b_id = list_recipients(db_path)[0]["id"]
    delete_recipient(db_path, b_id)
    assert get_total_recipient_count(db_path) == 0

    delete_group(db_path, gid)
    assert list_groups(db_path) == []


def test_history_and_24h_counter(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)

    now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(hours=25)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_ts_1 = (now - timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_ts_2 = (now - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")

    record_send(
        db_path,
        subject="Old Circular",
        body="Body",
        recipient_count=100,
        sent_count=100,
        failed_count=0,
        status="sent",
        is_test=False,
        pdf_path="circulars/old.pdf",
        recipient_results=[{"email": "x@edu.in", "status": "sent", "error_reason": None}],
        timestamp=old_ts,
    )
    send_id = record_send(
        db_path,
        subject="Recent Circular",
        body="Body 2",
        recipient_count=45,
        sent_count=44,
        failed_count=1,
        status="partial",
        is_test=False,
        pdf_path="circulars/recent.pdf",
        recipient_results=[
            {"email": "ok@edu.in", "status": "sent", "error_reason": None},
            {"email": "bad@edu.in", "status": "failed", "error_reason": "550 unknown"},
        ],
        timestamp=recent_ts_1,
    )
    record_send(
        db_path,
        subject="Test Send",
        body="Body 3",
        recipient_count=1,
        sent_count=1,
        failed_count=0,
        status="sent",
        is_test=True,
        pdf_path="circulars/test.pdf",
        recipient_results=[{"email": "sender@gmail.com", "status": "sent", "error_reason": None}],
        timestamp=recent_ts_2,
    )

    assert get_sent_count_last_24h(db_path, now=now) == 45

    history = get_send_history(db_path, limit=10)
    assert len(history) == 3
    assert history[0]["subject"] == "Test Send"
    assert history[0]["is_test"] is True

    logs = get_send_recipients_log(db_path, send_id)
    assert len(logs) == 2
    assert logs[1]["status"] == "failed"
    assert logs[1]["error_reason"] == "550 unknown"


def test_session_persistence_and_single_use_tokens(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)

    assert load_session_state(db_path) is None

    state = {
        "messages": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "display_messages": [{"role": "user", "content": "Hello"}],
        "draft_subject": "Hackathon Notice",
        "draft_body": "Dear Students,\n\nJoin us.",
        "selected_groups": ["3rd Year IT"],
        "extra_recipients_text": "extra@edu.in",
        "pending_question": "What is the venue?",
        "pending_tool_state": {"call_id": "1"},
        "pending_send_ready": True,
        "test_mode": False,
    }
    save_session_state(db_path, state)
    restored = load_session_state(db_path)
    assert restored is not None
    assert restored["draft_subject"] == "Hackathon Notice"
    assert restored["selected_groups"] == ["3rd Year IT"]
    assert restored["pending_question"] == "What is the venue?"
    assert restored["pending_send_ready"] is True
    assert restored["test_mode"] is False

    clear_session_state(db_path)
    assert load_session_state(db_path) is None

    assert consume_token(db_path, "tok-1") is True
    assert consume_token(db_path, "tok-1") is False
