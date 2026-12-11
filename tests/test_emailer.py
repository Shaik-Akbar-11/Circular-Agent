"""Tests for PDF rendering and mocked SMTP emailer behavior."""

from __future__ import annotations

import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from config import AppConfig
from db import get_send_history, get_send_recipients_log, init_db
from emailer import create_approval_token, send_circular
from pdf import render_circular_pdf_bytes


def _make_config(tmp_path: Path) -> AppConfig:
    db_path = tmp_path / "emailer.db"
    init_db(db_path)
    return AppConfig(
        gemini_api_key="dummy-key",
        gemini_model="gemini-2.5-flash",
        gmail_address="sender@gmail.com",
        gmail_app_password="abcdefghijklmnop",
        approval_secret="emailer-secret",
        db_path=db_path,
        circulars_dir=tmp_path / "circulars",
    )


def test_pdf_handles_unicode_punctuation_and_long_lines() -> None:
    pdf_bytes = render_circular_pdf_bytes(
        subject="Annual Tech Fest — 2026 “Innovate”",
        body=(
            "Dear Students,\n\n"
            "• Register at https://example.com/" + ("a" * 100) + "\n"
            "• Smart quotes ‘single’ and ellipsis…\n\n"
            "Regards,\nPrincipal"
        ),
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def test_emailer_bcc_envelope_and_pdf_attachment(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sent_calls: list[dict[str, Any]] = []

    class FakeSMTP:
        def send_message(
            self, msg: EmailMessage, from_addr: str = "", to_addrs: list[str] | None = None
        ) -> dict[str, Any]:
            sent_calls.append(
                {
                    "msg": msg,
                    "from_addr": from_addr,
                    "to_addrs": list(to_addrs or []),
                }
            )
            return {}

        def quit(self) -> None:
            return None

    recipients = ["student1@edu.in", "student2@edu.in"]
    token = create_approval_token("Hackathon", "Details inside.", recipients, False, cfg.approval_secret)
    report = send_circular(
        "Hackathon",
        "Details inside.",
        recipients,
        token,
        is_test=False,
        config=cfg,
        smtp_factory=lambda *_: FakeSMTP(),
    )

    assert report.sent_count == 2
    assert report.failed_count == 0
    assert report.status == "sent"
    assert len(sent_calls) == 1

    msg: EmailMessage = sent_calls[0]["msg"]
    assert msg["From"] == "sender@gmail.com"
    assert msg["To"] == "sender@gmail.com"
    assert "Bcc" not in msg
    assert "Cc" not in msg
    assert sent_calls[0]["to_addrs"] == ["student1@edu.in", "student2@edu.in"]

    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_content_type() == "application/pdf"
    assert attachments[0].get_payload(decode=True).startswith(b"%PDF-")
    assert Path(report.pdf_path).exists()


def test_emailer_batching_and_delay(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    batches_seen: list[list[str]] = []
    sleeps: list[float] = []
    progress_updates: list[tuple[int, int]] = []

    class FakeSMTP:
        def send_message(self, msg: EmailMessage, from_addr: str = "", to_addrs: list[str] | None = None) -> dict[str, Any]:
            batches_seen.append(list(to_addrs or []))
            return {}

        def quit(self) -> None:
            return None

    recipients = [f"s{i:03d}@edu.in" for i in range(120)]
    token = create_approval_token("Batch Test", "Body", recipients, False, cfg.approval_secret)

    report = send_circular(
        "Batch Test",
        "Body",
        recipients,
        token,
        is_test=False,
        config=cfg,
        smtp_factory=lambda *_: FakeSMTP(),
        sleep_fn=lambda sec: sleeps.append(sec),
        progress_callback=lambda done, tot: progress_updates.append((done, tot)),
    )

    assert [len(b) for b in batches_seen] == [50, 50, 20]
    assert sleeps == [2.0, 2.0]
    assert report.sent_count == 120
    assert progress_updates == [(50, 120), (100, 120), (120, 120)]


def test_emailer_partial_refusal_recorded(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    class PartialRefuseSMTP:
        def send_message(self, msg: EmailMessage, from_addr: str = "", to_addrs: list[str] | None = None) -> dict[str, Any]:
            return {"bad@edu.in": (550, b"5.1.1 User unknown")}

        def quit(self) -> None:
            return None

    recipients = ["good@edu.in", "bad@edu.in"]
    token = create_approval_token("Notice", "Body", recipients, False, cfg.approval_secret)
    report = send_circular(
        "Notice",
        "Body",
        recipients,
        token,
        is_test=False,
        config=cfg,
        smtp_factory=lambda *_: PartialRefuseSMTP(),
    )

    assert report.status == "partial"
    assert report.sent_count == 1
    assert report.failed_count == 1
    assert report.failed_recipients[0]["email"] == "bad@edu.in"
    assert "550" in report.failed_recipients[0]["error_reason"]

    logs = get_send_recipients_log(cfg.db_path, report.send_id)
    assert [l["status"] for l in logs] == ["failed", "sent"]  # sorted: bad, good


def test_emailer_full_batch_failure_retries_individually(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    calls: list[list[str]] = []

    class BatchFailThenIndividualSMTP:
        def send_message(self, msg: EmailMessage, from_addr: str = "", to_addrs: list[str] | None = None) -> dict[str, Any]:
            addrs = list(to_addrs or [])
            calls.append(addrs)
            if len(addrs) > 1:
                raise smtplib.SMTPRecipientsRefused(
                    {a: (451, b"Temporary batch failure") for a in addrs}
                )
            if addrs == ["bad@edu.in"]:
                return {"bad@edu.in": (550, b"Mailbox unavailable")}
            return {}

        def quit(self) -> None:
            return None

    recipients = ["a@edu.in", "bad@edu.in", "c@edu.in"]
    token = create_approval_token("Retry Notice", "Body", recipients, False, cfg.approval_secret)
    report = send_circular(
        "Retry Notice",
        "Body",
        recipients,
        token,
        is_test=False,
        config=cfg,
        smtp_factory=lambda *_: BatchFailThenIndividualSMTP(),
    )

    assert calls == [
        ["a@edu.in", "bad@edu.in", "c@edu.in"],
        ["a@edu.in"],
        ["bad@edu.in"],
        ["c@edu.in"],
    ]
    assert report.status == "partial"
    assert report.sent_count == 2
    assert report.failed_count == 1
    assert report.failed_recipients[0]["email"] == "bad@edu.in"


def test_emailer_test_mode_sends_only_to_sender(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    calls: list[list[str]] = []

    class FakeSMTP:
        def send_message(self, msg: EmailMessage, from_addr: str = "", to_addrs: list[str] | None = None) -> dict[str, Any]:
            calls.append(list(to_addrs or []))
            return {}

        def quit(self) -> None:
            return None

    recipients = ["student1@edu.in", "student2@edu.in"]
    token = create_approval_token("Test Mode", "Body", recipients, True, cfg.approval_secret)
    report = send_circular(
        "Test Mode",
        "Body",
        recipients,
        token,
        is_test=True,
        config=cfg,
        smtp_factory=lambda *_: FakeSMTP(),
    )

    assert calls == [["sender@gmail.com"]]
    assert report.is_test is True
    assert report.recipient_count == 1
    assert report.sent_count == 1

    history = get_send_history(cfg.db_path, limit=5)
    assert history[0]["is_test"] is True
    assert history[0]["recipient_count"] == 1
