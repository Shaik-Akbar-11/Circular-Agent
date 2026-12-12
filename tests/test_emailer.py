"""Tests for PDF rendering and mocked Brevo HTTPS transactional emailer."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests

from config import AppConfig
from db import (
    get_next_ref_serial,
    get_send_history,
    get_send_recipients_log,
    init_db,
)
from emailer import BREVO_API_URL, create_approval_token, send_circular
from circular_pdf import CircularData, render_circular_pdf_bytes


class _FakeResponse:
    def __init__(self, status_code: int, body: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self) -> dict[str, Any]:
        if self._body is None:
            raise ValueError("No JSON")
        return self._body


def _make_config(tmp_path: Path) -> AppConfig:
    db_path = tmp_path / "emailer.db"
    init_db(db_path)
    return AppConfig(
        gemini_api_key="dummy-key",
        gemini_model="gemini-2.5-flash",
        brevo_api_key="xkeysib-test-secret",
        sender_email="sender@gmail.com",
        sender_name="Circular Agent",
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


def test_brevo_bcc_payload_and_pdf_attachment(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    requests_seen: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeResponse:
        requests_seen.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        return _FakeResponse(201, {"messageId": "<msg-1@brevo>"})

    recipients = ["student1@edu.in", "student2@edu.in"]
    token = create_approval_token("Hackathon", "Details inside.", recipients, False, cfg.approval_secret)
    report = send_circular(
        "Hackathon",
        "Details inside.",
        recipients,
        token,
        is_test=False,
        config=cfg,
        request_fn=fake_post,
    )

    assert report.sent_count == 2
    assert report.failed_count == 0
    assert report.status == "sent"
    assert len(requests_seen) == 1

    req = requests_seen[0]
    assert req["url"] == BREVO_API_URL
    assert req["headers"]["api-key"] == "xkeysib-test-secret"
    assert req["timeout"] == 30

    payload = req["json"]
    assert payload["sender"] == {"name": "Circular Agent", "email": "sender@gmail.com"}
    assert payload["to"] == [{"email": "sender@gmail.com"}]
    assert payload["bcc"] == [
        {"email": "student1@edu.in"},
        {"email": "student2@edu.in"},
    ]
    assert payload["subject"] == "Hackathon"
    assert payload["textContent"] == "Details inside."

    assert len(payload["attachment"]) == 1
    att = payload["attachment"][0]
    assert att["name"].endswith(".pdf")
    decoded_pdf = base64.b64decode(att["content"])
    assert decoded_pdf.startswith(b"%PDF-")
    assert Path(report.pdf_path).exists()


def test_brevo_batching_and_delay(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    batches_seen: list[list[str]] = []
    sleeps: list[float] = []
    progress_updates: list[tuple[int, int]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeResponse:
        batches_seen.append([item["email"] for item in json["bcc"]])
        return _FakeResponse(201, {"messageId": "<ok>"})

    recipients = [f"s{i:03d}@edu.in" for i in range(120)]
    token = create_approval_token("Batch Test", "Body", recipients, False, cfg.approval_secret)

    report = send_circular(
        "Batch Test",
        "Body",
        recipients,
        token,
        is_test=False,
        config=cfg,
        request_fn=fake_post,
        sleep_fn=lambda sec: sleeps.append(sec),
        progress_callback=lambda done, tot: progress_updates.append((done, tot)),
    )

    assert [len(b) for b in batches_seen] == [50, 50, 20]
    assert sleeps == [2.0, 2.0]
    assert report.sent_count == 120
    assert progress_updates == [(50, 120), (100, 120), (120, 120)]


def test_brevo_batch_failure_retries_individually_and_records_partial(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    calls: list[list[str]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeResponse:
        if "bcc" in json:
            addrs = [item["email"] for item in json["bcc"]]
            calls.append(addrs)
            return _FakeResponse(400, {"code": "invalid_parameter", "message": "Invalid email bad@edu.in"})
        addr = json["to"][0]["email"]
        calls.append([addr])
        if addr == "bad@edu.in":
            return _FakeResponse(400, {"code": "invalid_parameter", "message": "Invalid email bad@edu.in"})
        return _FakeResponse(201, {"messageId": "<ok>"})

    recipients = ["a@edu.in", "bad@edu.in", "c@edu.in"]
    token = create_approval_token("Retry Notice", "Body", recipients, False, cfg.approval_secret)
    report = send_circular(
        "Retry Notice",
        "Body",
        recipients,
        token,
        is_test=False,
        config=cfg,
        request_fn=fake_post,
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
    assert "400" in report.failed_recipients[0]["error_reason"]

    logs = get_send_recipients_log(cfg.db_path, report.send_id)
    assert [l["status"] for l in logs] == ["sent", "failed", "sent"]


def test_brevo_api_auth_error_and_timeout_recorded_without_crashing(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    # Case 1: 401 Unauthorized
    def unauthorized_post(*args: Any, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(401, {"code": "unauthorized", "message": "Key not found"})

    tok1 = create_approval_token("Auth Fail", "Body", ["x@edu.in"], False, cfg.approval_secret)
    rep1 = send_circular(
        "Auth Fail",
        "Body",
        ["x@edu.in"],
        tok1,
        is_test=False,
        config=cfg,
        request_fn=unauthorized_post,
    )
    assert rep1.status == "failed"
    assert rep1.sent_count == 0
    assert rep1.failed_count == 1
    assert "401" in rep1.failed_recipients[0]["error_reason"]
    assert "xkeysib-test-secret" not in rep1.failed_recipients[0]["error_reason"]

    # Case 2: Request timeout
    def timeout_post(*args: Any, **kwargs: Any) -> _FakeResponse:
        raise requests.Timeout("timed out")

    tok2 = create_approval_token("Timeout Fail", "Body", ["y@edu.in"], False, cfg.approval_secret)
    rep2 = send_circular(
        "Timeout Fail",
        "Body",
        ["y@edu.in"],
        tok2,
        is_test=False,
        config=cfg,
        request_fn=timeout_post,
    )
    assert rep2.status == "failed"
    assert "timed out" in rep2.failed_recipients[0]["error_reason"].lower()

    history = get_send_history(cfg.db_path, limit=10)
    assert len(history) == 2
    assert history[0]["status"] == "failed"


def test_brevo_test_mode_sends_only_to_sender(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    payloads: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeResponse:
        payloads.append(json)
        return _FakeResponse(201, {"messageId": "<test-ok>"})

    recipients = ["student1@edu.in", "student2@edu.in"]
    token = create_approval_token("Test Mode", "Body", recipients, True, cfg.approval_secret)
    report = send_circular(
        "Test Mode",
        "Body",
        recipients,
        token,
        is_test=True,
        config=cfg,
        request_fn=fake_post,
    )

    assert len(payloads) == 1
    assert payloads[0]["to"] == [{"email": "sender@gmail.com"}]
    assert "bcc" not in payloads[0]
    assert report.is_test is True
    assert report.recipient_count == 1
    assert report.sent_count == 1

    history = get_send_history(cfg.db_path, limit=5)
    assert history[0]["is_test"] is True
    assert history[0]["recipient_count"] == 1


def test_ref_serial_increments_only_on_real_send(tmp_path: Path) -> None:
    cfg = AppConfig(
        gemini_api_key="dummy-key",
        gemini_model="gemini-2.5-flash",
        brevo_api_key="xkeysib-test-secret",
        sender_email="sender@gmail.com",
        sender_name="Circular Agent",
        institution_name="ADITYA UNIVERSITY",
        ref_prefix="AUS/Registrar/GC",
        approval_secret="emailer-secret",
        db_path=tmp_path / "ref_send.db",
        circulars_dir=tmp_path / "circulars",
    )
    init_db(cfg.db_path)

    payloads: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: int) -> _FakeResponse:
        payloads.append(json)
        return _FakeResponse(201, {"messageId": "<ok>"})

    draft = CircularData(
        subject="Staff Circular",
        paragraphs=["All staff members are informed of the holiday on Monday."],
        ref_no="AUS/Registrar/GC/2026/1",
        issue_date="07.12.2026",
        signatory="REGISTRAR",
        addressee="All the Staff members",
    )
    recipients = ["staff1@edu.in"]

    # Test send does NOT increment ref_counters
    tok_test = create_approval_token(
        draft.subject, "Body", recipients, True, cfg.approval_secret, draft=draft
    )
    send_circular(
        draft.subject,
        "Body",
        recipients,
        tok_test,
        is_test=True,
        draft=draft,
        config=cfg,
        request_fn=fake_post,
    )
    assert get_next_ref_serial(cfg.db_path, 2026) == 1

    # Real send DOES increment ref_counters for 2026 and formats structured email text
    tok_real = create_approval_token(
        draft.subject, "Body", recipients, False, cfg.approval_secret, draft=draft
    )
    send_circular(
        draft.subject,
        "Body",
        recipients,
        tok_real,
        is_test=False,
        draft=draft,
        config=cfg,
        request_fn=fake_post,
    )
    assert get_next_ref_serial(cfg.db_path, 2026) == 2
    assert "All staff members are informed of the holiday on Monday." in payloads[-1]["textContent"]
    assert "REGISTRAR" in payloads[-1]["textContent"]
