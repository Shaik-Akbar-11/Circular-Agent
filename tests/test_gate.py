"""Tests for the single-use HMAC approval gate on send_circular."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config import AppConfig
from db import init_db
from circular_pdf import CircularData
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


def test_approval_token_invalidated_when_any_structured_field_changes(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    recipients = ["staff@edu.in"]
    base_draft = CircularData(
        subject="Faculty Meeting",
        paragraphs=["Meeting at 3 PM in Board Room."],
        ref_no="AUS/Registrar/GC/2026/10",
        issue_date="07.12.2026",
        signatory="REGISTRAR",
        addressee="All Staff members",
        encl="Agenda copy.",
        copy_to=["Dean Academics"],
    )
    token = create_approval_token(
        subject=base_draft.subject,
        body="Meeting at 3 PM in Board Room.",
        recipients=recipients,
        is_test=False,
        secret=cfg.approval_secret,
        draft=base_draft,
    )

    mutations = [
        {"subject": "Changed Meeting"},
        {"ref_no": "AUS/Registrar/GC/2026/99"},
        {"issue_date": "08.12.2026"},
        {"paragraphs": ["Meeting moved to 4 PM."]},
        {"encl": "Updated agenda."},
        {"addressee": "All Faculty"},
        {"copy_to": ["Dean Academics", "Principal"]},
        {"signatory": "PRINCIPAL"},
    ]
    for patch in mutations:
        tampered = CircularData(**{**base_draft.to_dict(), **patch})
        with pytest.raises(ApprovalRequiredError):
            send_circular(
                tampered.subject,
                "Meeting at 3 PM in Board Room.",
                recipients,
                token,
                is_test=False,
                draft=tampered,
                config=cfg,
                request_fn=_noop_post,
            )


def test_token_covers_pdf_sha256_departments_and_years(tmp_path: Path) -> None:
    import hashlib
    from circular_pdf import render_circular_pdf_bytes

    cfg = _make_config(tmp_path)
    pdf_a = render_circular_pdf_bytes(
        CircularData(
            subject="PDF A",
            paragraphs=["Original circular PDF."],
            issue_date="16.12.2026",
            signatory="REGISTRAR",
            addressee="All IT 1st Year",
        )
    )
    pdf_b = render_circular_pdf_bytes(
        CircularData(
            subject="PDF B",
            paragraphs=["Different circular PDF."],
            issue_date="16.12.2026",
            signatory="REGISTRAR",
            addressee="All IT 1st Year",
        )
    )
    sha_a = hashlib.sha256(pdf_a).hexdigest()
    recipients = ["it1@edu.in"]
    token = create_approval_token(
        subject="Uploaded Circular",
        body="Please find the attached circular.",
        recipients=recipients,
        is_test=False,
        secret=cfg.approval_secret,
        pdf_sha256=sha_a,
        selected_departments=["IT"],
        selected_years=["1st year"],
    )

    # Tampered PDF bytes fail
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Uploaded Circular",
            "Please find the attached circular.",
            recipients,
            token,
            is_test=False,
            selected_departments=["IT"],
            selected_years=["1st year"],
            raw_pdf_bytes=pdf_b,
            uploaded_pdf_name="notice.pdf",
            config=cfg,
            request_fn=_noop_post,
        )

    # Tampered department selection fails
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Uploaded Circular",
            "Please find the attached circular.",
            recipients,
            token,
            is_test=False,
            selected_departments=["CSE"],
            selected_years=["1st year"],
            raw_pdf_bytes=pdf_a,
            uploaded_pdf_name="notice.pdf",
            config=cfg,
            request_fn=_noop_post,
        )

    # Tampered year selection fails
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Uploaded Circular",
            "Please find the attached circular.",
            recipients,
            token,
            is_test=False,
            selected_departments=["IT"],
            selected_years=["3rd year"],
            raw_pdf_bytes=pdf_a,
            uploaded_pdf_name="notice.pdf",
            config=cfg,
            request_fn=_noop_post,
        )

    # Exact match sends verbatim PDF bytes and logs hash + metadata
    report = send_circular(
        "Uploaded Circular",
        "Please find the attached circular.",
        recipients,
        token,
        is_test=False,
        selected_departments=["IT"],
        selected_years=["1st year"],
        raw_pdf_bytes=pdf_a,
        uploaded_pdf_name="notice.pdf",
        config=cfg,
        request_fn=_noop_post,
    )
    assert Path(report.pdf_path).read_bytes() == pdf_a

    # Single-use replay rejected
    with pytest.raises(ApprovalRequiredError):
        send_circular(
            "Uploaded Circular",
            "Please find the attached circular.",
            recipients,
            token,
            is_test=False,
            selected_departments=["IT"],
            selected_years=["1st year"],
            raw_pdf_bytes=pdf_a,
            uploaded_pdf_name="notice.pdf",
            config=cfg,
            request_fn=_noop_post,
        )
