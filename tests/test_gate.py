"""Tests for the single-use HMAC approval gate on send_circular."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config import AppConfig
from db import init_db
from emailer import ApprovalRequiredError, create_approval_token, send_circular


class _FakeHttpResp:
    status_code = 201

    def json(self) -> dict[str, Any]:
        return {"messageId": "<ok@brevo>"}


def _noop_post(*args: Any, **kwargs: Any) -> _FakeHttpResp:
    return _FakeHttpResp()


def _make_config(tmp_path: Path) -> AppConfig:
    db_path = tmp_path / "gate.db"
    init_db(db_path)
    return AppConfig(
        gemini_api_key="dummy-key",
        gemini_model="gemini-2.5-flash",
        brevo_api_key="brevo-dummy-key",
        sender_email="sender@gmail.com",
        approval_secret="super-secret-hmac-key",
        db_path=db_path,
        circulars_dir=tmp_path / "circulars",
    )


def test_send_circular_rejects_missing_or_malformed_token(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Test Subject",
            "Test Body",
            ["student@edu.in"],
            None,
            is_test=False,
            config=cfg,
            request_fn=_noop_post,
        )

    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Test Subject",
            "Test Body",
            ["student@edu.in"],
            "forged.token",
            is_test=False,
            config=cfg,
            request_fn=_noop_post,
        )


def test_send_circular_rejects_tampered_content_or_recipients(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    recipients = ["a@edu.in", "b@edu.in"]
    token = create_approval_token(
        subject="Hackathon Notice",
        body="Join at 10 AM.",
        recipients=recipients,
        is_test=False,
        secret=cfg.approval_secret,
    )

    # Subject modified after approval
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Modified Subject",
            "Join at 10 AM.",
            recipients,
            token,
            is_test=False,
            config=cfg,
            request_fn=_noop_post,
        )

    # Body modified after approval
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Hackathon Notice",
            "Join at 11 AM.",
            recipients,
            token,
            is_test=False,
            config=cfg,
            request_fn=_noop_post,
        )

    # Recipient list modified after approval
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Hackathon Notice",
            "Join at 10 AM.",
            ["a@edu.in", "c@edu.in"],
            token,
            is_test=False,
            config=cfg,
            request_fn=_noop_post,
        )

    # Test-mode flag modified after approval
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Hackathon Notice",
            "Join at 10 AM.",
            recipients,
            token,
            is_test=True,
            config=cfg,
            request_fn=_noop_post,
        )


def test_send_circular_token_is_single_use(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    recipients = ["b@edu.in", "a@edu.in"]
    token = create_approval_token(
        subject="Exam Schedule",
        body="Exams begin Monday.",
        recipients=recipients,
        is_test=False,
        secret=cfg.approval_secret,
    )

    # First call succeeds (even if recipient order differs)
    report = send_circular(
        "Exam Schedule",
        "Exams begin Monday.",
        ["a@edu.in", "b@edu.in"],
        token,
        is_test=False,
        config=cfg,
        request_fn=_noop_post,
    )
    assert report.sent_count == 2

    # Second call with the same token must be rejected
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Exam Schedule",
            "Exams begin Monday.",
            recipients,
            token,
            is_test=False,
            config=cfg,
            request_fn=_noop_post,
        )
