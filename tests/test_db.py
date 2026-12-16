"""Tests for SQLite history, 24-hour recipient counter, session persistence, and no saved-recipient code."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import db
from config import ConfigError, load_config
from db import (
    clear_session_state,
    consume_token,
    get_connection,
    get_send_history,
    get_send_recipients_log,
    get_sent_count_last_24h,
    init_db,
    load_session_state,
    record_send,
    save_session_state,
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


def test_no_saved_recipients_functions_and_tables_preserved(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_db(db_path)

    for removed in (
        "create_group",
        "list_groups",
        "add_recipients",
        "get_group_recipients",
        "list_recipients",
        "get_total_recipient_count",
    ):
        assert not hasattr(db, removed)

    # Existing DB tables are preserved without dropping anything
    with get_connection(db_path) as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"groups", "recipients", "group_members", "send_history", "app_session"}.issubset(tables)


def test_history_and_24h_counter_and_uploaded_metadata(tmp_path: Path) -> None:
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
        pdf_hash="abc123def456",
        pdf_name="exam_notice.pdf",
        departments=["IT", "CSE"],
        years=["3rd year"],
        is_uploaded=True,
        source_page="Dashboard",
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

    uploaded_row = history[1]
    assert uploaded_row["is_uploaded"] is True
    assert uploaded_row["pdf_hash"] == "abc123def456"
    assert uploaded_row["pdf_name"] == "exam_notice.pdf"
    assert uploaded_row["departments"] == ["IT", "CSE"]
    assert uploaded_row["years"] == ["3rd year"]
    assert uploaded_row["source_page"] == "Dashboard"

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
        "draft_body": "Join us.",
        "selected_groups": [],
        "extra_recipients_text": "",
        "pending_question": None,
        "pending_tool_state": None,
        "pending_send_ready": True,
        "test_mode": False,
    }
    save_session_state(db_path, state)
    restored = load_session_state(db_path)
    assert restored is not None
    assert restored["draft_subject"] == "Hackathon Notice"
    assert restored["pending_send_ready"] is True
    assert restored["test_mode"] is False

    clear_session_state(db_path)
    assert load_session_state(db_path) is None

    assert consume_token(db_path, "tok-1") is True
    assert consume_token(db_path, "tok-1") is False
