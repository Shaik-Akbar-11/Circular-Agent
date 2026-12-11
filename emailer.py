"""Approval gate and Gmail SMTP-over-SSL email sender."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import smtplib
import time
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

from config import AppConfig, load_config
from db import consume_token, init_db, normalize_email, record_send
from pdf import generate_circular_pdf

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
BATCH_SIZE = 50
BATCH_DELAY_SECONDS = 2.0


class ApprovalRequiredError(PermissionError):
    """Raised when send_circular is invoked without a valid, unused approval token."""


@dataclass(frozen=True)
class SendReport:
    """Summary of a completed send operation."""

    send_id: int
    recipient_count: int
    sent_count: int
    failed_count: int
    status: str
    is_test: bool
    pdf_path: str
    failed_recipients: list[dict[str, str]]
    recipient_results: list[dict[str, Any]]


def _canonical_recipients(recipients: list[str]) -> list[str]:
    return sorted({normalize_email(r) for r in recipients if normalize_email(r)})


def _build_hmac_payload(
    nonce: str,
    subject: str,
    body: str,
    recipients: list[str],
    is_test: bool,
) -> bytes:
    payload = {
        "nonce": nonce,
        "subject": subject,
        "body": body,
        "recipients": _canonical_recipients(recipients),
        "is_test": bool(is_test),
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")


def create_approval_token(
    subject: str,
    body: str,
    recipients: list[str],
    is_test: bool,
    secret: str,
) -> str:
    """Create a single-use HMAC approval token bound to exact send parameters."""
    if not secret:
        raise ValueError("Approval secret must not be empty.")
    nonce = secrets.token_hex(16)
    message = _build_hmac_payload(nonce, subject, body, recipients, is_test)
    sig = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return f"{nonce}.{sig}"


def verify_approval_token(
    approval: str | None,
    *,
    subject: str,
    body: str,
    recipients: list[str],
    is_test: bool,
    secret: str,
) -> bool:
    """Verify HMAC signature of an approval token without consuming it."""
    if not approval or not isinstance(approval, str) or "." not in approval:
        return False
    nonce, _, provided_sig = approval.partition(".")
    if not nonce or not provided_sig:
        return False
    message = _build_hmac_payload(nonce, subject, body, recipients, is_test)
    expected_sig = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)


def _build_email_message(
    *,
    sender_address: str,
    subject: str,
    body: str,
    pdf_bytes: bytes,
    pdf_filename: str,
) -> EmailMessage:
    """Build plain-text MIME message with PDF attachment and NO Bcc header."""
    msg = EmailMessage()
    msg["From"] = sender_address
    msg["To"] = sender_address
    msg["Subject"] = subject
    msg.set_content(body)
    msg.add_attachment(
        pdf_bytes,
        maintype="application",
        subtype="pdf",
        filename=pdf_filename,
    )
    return msg


def _open_smtp_connection(
    sender_address: str, app_password: str
) -> smtplib.SMTP_SSL:
    server = smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30)
    server.login(sender_address, app_password)
    return server


def send_circular(
    subject: str,
    body: str,
    recipients: list[str],
    approval: str | None,
    *,
    is_test: bool = True,
    config: AppConfig | None = None,
    smtp_factory: Callable[[str, str], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_callback: Callable[[int, int], None] | None = None,
) -> SendReport:
    """Send circular email with PDF attachment after validating & consuming approval token.

    This function is NOT model-visible and enforces the HMAC approval gate.
    """
    cfg = config or load_config()
    init_db(cfg.db_path)

    clean_subject = subject.strip()
    clean_body = body.strip()
    if not clean_subject or not clean_body:
        raise ValueError("Subject and body must be non-empty.")

    if not verify_approval_token(
        approval,
        subject=subject,
        body=body,
        recipients=recipients,
        is_test=is_test,
        secret=cfg.approval_secret,
    ):
        raise ApprovalRequiredError(
            "Valid approval token is required before sending circulars."
        )

    assert approval is not None  # verified above
    if not consume_token(cfg.db_path, approval):
        raise ApprovalRequiredError(
            "This approval token has already been used. Please approve again to send."
        )

    effective_recipients = (
        [cfg.gmail_address]
        if is_test
        else _canonical_recipients(recipients)
    )
    if not effective_recipients:
        raise ValueError("At least one valid recipient is required.")

    pdf_path: Path = generate_circular_pdf(
        subject=clean_subject,
        body=clean_body,
        output_dir=cfg.circulars_dir,
    )
    pdf_bytes = pdf_path.read_bytes()
    msg = _build_email_message(
        sender_address=cfg.gmail_address,
        subject=clean_subject,
        body=clean_body,
        pdf_bytes=pdf_bytes,
        pdf_filename=pdf_path.name,
    )

    connect = smtp_factory or _open_smtp_connection
    total = len(effective_recipients)
    completed = 0
    recipient_results: list[dict[str, Any]] = []

    batches = [
        effective_recipients[i : i + BATCH_SIZE]
        for i in range(0, total, BATCH_SIZE)
    ]

    server = None
    try:
        server = connect(cfg.gmail_address, cfg.gmail_app_password)
        for batch_idx, batch in enumerate(batches):
            if batch_idx > 0:
                sleep_fn(BATCH_DELAY_SECONDS)

            batch_failed_completely = False
            refused: dict[str, Any] = {}
            try:
                refused = server.send_message(
                    msg, from_addr=cfg.gmail_address, to_addrs=batch
                ) or {}
                if len(refused) == len(batch):
                    batch_failed_completely = True
            except smtplib.SMTPRecipientsRefused as exc:
                logger.warning(
                    "Entire batch of %d refused; retrying individually.", len(batch)
                )
                batch_failed_completely = True
            except (smtplib.SMTPException, OSError) as exc:
                logger.warning(
                    "Batch send error (%s); retrying %d addresses individually.",
                    type(exc).__name__,
                    len(batch),
                )
                batch_failed_completely = True

            if not batch_failed_completely:
                for addr in batch:
                    if addr in refused:
                        reason = str(refused[addr])
                        recipient_results.append(
                            {"email": addr, "status": "failed", "error_reason": reason}
                        )
                    else:
                        recipient_results.append(
                            {"email": addr, "status": "sent", "error_reason": None}
                        )
                completed += len(batch)
                if progress_callback:
                    progress_callback(completed, total)
            else:
                # Re-open connection if needed and retry one by one
                for addr in batch:
                    try:
                        single_refused = server.send_message(
                            msg, from_addr=cfg.gmail_address, to_addrs=[addr]
                        ) or {}
                        if addr in single_refused:
                            recipient_results.append(
                                {
                                    "email": addr,
                                    "status": "failed",
                                    "error_reason": str(single_refused[addr]),
                                }
                            )
                        else:
                            recipient_results.append(
                                {"email": addr, "status": "sent", "error_reason": None}
                            )
                    except smtplib.SMTPRecipientsRefused as single_exc:
                        reason = str(single_exc.recipients.get(addr, single_exc))
                        recipient_results.append(
                            {"email": addr, "status": "failed", "error_reason": reason}
                        )
                    except (smtplib.SMTPException, OSError) as single_exc:
                        # Attempt reconnect once on dropped connection
                        try:
                            try:
                                server.quit()
                            except Exception:
                                pass
                            server = connect(cfg.gmail_address, cfg.gmail_app_password)
                            retry_refused = server.send_message(
                                msg, from_addr=cfg.gmail_address, to_addrs=[addr]
                            ) or {}
                            if addr in retry_refused:
                                recipient_results.append(
                                    {
                                        "email": addr,
                                        "status": "failed",
                                        "error_reason": str(retry_refused[addr]),
                                    }
                                )
                            else:
                                recipient_results.append(
                                    {"email": addr, "status": "sent", "error_reason": None}
                                )
                        except Exception as retry_exc:
                            recipient_results.append(
                                {
                                    "email": addr,
                                    "status": "failed",
                                    "error_reason": str(retry_exc),
                                }
                            )
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, total)
    finally:
        if server is not None:
            try:
                server.quit()
            except Exception:
                pass

    sent_count = sum(1 for r in recipient_results if r["status"] == "sent")
    failed_recipients = [
        {"email": r["email"], "error_reason": r["error_reason"] or "Unknown error"}
        for r in recipient_results
        if r["status"] == "failed"
    ]
    failed_count = len(failed_recipients)
    if failed_count == 0:
        status = "sent"
    elif sent_count == 0:
        status = "failed"
    else:
        status = "partial"

    send_id = record_send(
        cfg.db_path,
        subject=clean_subject,
        body=clean_body,
        recipient_count=total,
        sent_count=sent_count,
        failed_count=failed_count,
        status=status,
        is_test=is_test,
        pdf_path=str(pdf_path),
        recipient_results=recipient_results,
    )
    logger.info(
        "Send recorded (id=%d, test=%s, total=%d, sent=%d, failed=%d)",
        send_id,
        is_test,
        total,
        sent_count,
        failed_count,
    )
    return SendReport(
        send_id=send_id,
        recipient_count=total,
        sent_count=sent_count,
        failed_count=failed_count,
        status=status,
        is_test=is_test,
        pdf_path=str(pdf_path),
        failed_recipients=failed_recipients,
        recipient_results=recipient_results,
    )
