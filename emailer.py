"""Approval gate and Brevo Transactional Email HTTPS API sender."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests

from config import AppConfig, load_config
from db import (
    consume_token,
    increment_ref_serial,
    init_db,
    normalize_email,
    record_send,
)
from circular_pdf import (
    CircularData,
    compose_circular_email_body,
    generate_circular_pdf,
    sanitize_filename,
)

logger = logging.getLogger(__name__)

BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"
REQUEST_TIMEOUT_SECONDS = 30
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
    draft: CircularData | None = None,
    pdf_sha256: str | None = None,
    selected_departments: list[str] | None = None,
    selected_years: list[str] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "nonce": nonce,
        "subject": subject,
        "body": body,
        "recipients": _canonical_recipients(recipients),
        "is_test": bool(is_test),
    }
    if draft is not None:
        payload["draft"] = draft.to_dict()
    if pdf_sha256 is not None:
        payload["pdf_sha256"] = str(pdf_sha256)
    if selected_departments is not None:
        payload["selected_departments"] = sorted(
            {str(d).strip() for d in selected_departments if str(d).strip()}
        )
    if selected_years is not None:
        payload["selected_years"] = sorted(
            {str(y).strip() for y in selected_years if str(y).strip()}
        )
    return json.dumps(
        payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False
    ).encode("utf-8")


def create_approval_token(
    subject: str,
    body: str,
    recipients: list[str],
    is_test: bool,
    secret: str,
    *,
    draft: CircularData | None = None,
    pdf_sha256: str | None = None,
    selected_departments: list[str] | None = None,
    selected_years: list[str] | None = None,
) -> str:
    """Create a single-use HMAC approval token bound to exact send parameters."""
    if not secret:
        raise ValueError("Approval secret must not be empty.")
    nonce = secrets.token_hex(16)
    message = _build_hmac_payload(
        nonce,
        subject,
        body,
        recipients,
        is_test,
        draft=draft,
        pdf_sha256=pdf_sha256,
        selected_departments=selected_departments,
        selected_years=selected_years,
    )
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
    draft: CircularData | None = None,
    pdf_sha256: str | None = None,
    selected_departments: list[str] | None = None,
    selected_years: list[str] | None = None,
) -> bool:
    """Verify HMAC signature of an approval token without consuming it."""
    if not approval or not isinstance(approval, str) or "." not in approval:
        return False
    nonce, _, provided_sig = approval.partition(".")
    if not nonce or not provided_sig:
        return False
    message = _build_hmac_payload(
        nonce,
        subject,
        body,
        recipients,
        is_test,
        draft=draft,
        pdf_sha256=pdf_sha256,
        selected_departments=selected_departments,
        selected_years=selected_years,
    )
    expected_sig = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)


def _build_brevo_payload(
    *,
    sender_email: str,
    sender_name: str,
    recipients_batch: list[str],
    subject: str,
    body: str,
    pdf_b64: str,
    pdf_filename: str,
    is_test: bool,
) -> dict[str, Any]:
    """Build a Brevo v3 transactional email JSON payload with PDF attachment.

    For multi-recipient live sends, receivers are placed in `bcc` with `to`
    addressed to `sender_email` so recipients cannot see each other's emails.
    """
    payload: dict[str, Any] = {
        "sender": {"name": sender_name, "email": sender_email},
        "subject": subject,
        "textContent": body,
        "attachment": [{"content": pdf_b64, "name": pdf_filename}],
    }

    if is_test:
        payload["to"] = [{"email": sender_email}]
    elif len(recipients_batch) == 1:
        payload["to"] = [{"email": recipients_batch[0]}]
    else:
        payload["to"] = [{"email": sender_email}]
        bcc_list = [{"email": addr} for addr in recipients_batch if addr != sender_email]
        if bcc_list:
            payload["bcc"] = bcc_list

    return payload


def _extract_brevo_error(response: Any) -> str:
    """Extract a safe, human-readable error message from a non-2xx Brevo response."""
    status_code = getattr(response, "status_code", "unknown")
    detail = ""
    try:
        data = response.json()
        if isinstance(data, dict):
            code = data.get("code", "")
            msg = data.get("message", "")
            detail = f"{code}: {msg}".strip(": ")
    except Exception:
        detail = (getattr(response, "text", "") or "")[:300].strip()

    if detail:
        if status_code == 401:
            return (
                f"Brevo API HTTP {status_code}: {detail}. "
                "Verify BREVO_API_KEY is an active Brevo v3 API key (starts with xkeysib-, "
                "not an xsmtpsib- SMTP key) and restart the app after updating .env."
            )
        return f"Brevo API HTTP {status_code}: {detail}"
    return f"Brevo API HTTP {status_code}"


def _send_brevo_request(
    *,
    post_fn: Callable[..., Any],
    api_key: str,
    payload: dict[str, Any],
) -> tuple[bool, str | None]:
    """POST one email payload to Brevo HTTPS API; returns (ok, error_reason)."""
    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "api-key": api_key,
    }
    try:
        resp = post_fn(
            BREVO_API_URL,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.Timeout:
        return False, f"Brevo API request timed out after {REQUEST_TIMEOUT_SECONDS}s."
    except requests.RequestException as exc:
        return False, f"Brevo API network error ({type(exc).__name__}): {exc}"
    except Exception as exc:
        return False, f"Brevo API error ({type(exc).__name__}): {exc}"

    status_code = getattr(resp, "status_code", 0)
    if 200 <= status_code < 300:
        return True, None
    return False, _extract_brevo_error(resp)


def _extract_issue_year(draft: CircularData | None) -> int:
    """Extract the 4-digit year from draft.issue_date (DD.MM.YYYY), else current year."""
    if draft and draft.issue_date:
        parts = draft.issue_date.strip().split(".")
        if len(parts) == 3 and parts[2].isdigit() and len(parts[2]) == 4:
            return int(parts[2])
    return datetime.now().year


def _save_raw_uploaded_pdf(
    raw_pdf_bytes: bytes,
    output_dir: Path | str,
    original_filename: str | None,
) -> Path:
    """Save uploaded PDF bytes verbatim under output_dir with a safe timestamped filename."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(Path(original_filename or "uploaded_circular").stem)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = out_dir / f"{timestamp}_{stem}.pdf"
    counter = 1
    while candidate.exists():
        candidate = out_dir / f"{timestamp}_{stem}_{counter}.pdf"
        counter += 1
    candidate.write_bytes(raw_pdf_bytes)
    return candidate


def send_circular(
    subject: str,
    body: str,
    recipients: list[str],
    approval: str | None,
    *,
    is_test: bool = True,
    draft: CircularData | None = None,
    pdf_sha256: str | None = None,
    selected_departments: list[str] | None = None,
    selected_years: list[str] | None = None,
    raw_pdf_bytes: bytes | None = None,
    uploaded_pdf_name: str | None = None,
    is_uploaded: bool | None = None,
    source_page: str = "",
    config: AppConfig | None = None,
    request_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_callback: Callable[[int, int], None] | None = None,
) -> SendReport:
    """Send circular email with PDF attachment via Brevo HTTPS API after approval gate.

    This function is NOT model-visible and enforces the single-use HMAC approval gate.
    """
    cfg = config or load_config()
    init_db(cfg.db_path)

    if raw_pdf_bytes is not None:
        clean_subject = subject.strip()
        clean_body = body.strip()
    else:
        clean_subject = (draft.subject if draft is not None else subject).strip()
        clean_body = (
            compose_circular_email_body(draft) if draft is not None else body.strip()
        )
    if not clean_subject or not clean_body:
        raise ValueError("Subject and body must be non-empty.")

    effective_pdf_sha256 = (
        hashlib.sha256(raw_pdf_bytes).hexdigest()
        if raw_pdf_bytes is not None
        else pdf_sha256
    )

    if not verify_approval_token(
        approval,
        subject=subject,
        body=body,
        recipients=recipients,
        is_test=is_test,
        secret=cfg.approval_secret,
        draft=draft,
        pdf_sha256=effective_pdf_sha256,
        selected_departments=selected_departments,
        selected_years=selected_years,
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
        [cfg.sender_email] if is_test else _canonical_recipients(recipients)
    )
    if not effective_recipients:
        raise ValueError("At least one valid recipient is required.")

    effective_is_uploaded = (
        is_uploaded if is_uploaded is not None else (raw_pdf_bytes is not None)
    )
    if raw_pdf_bytes is not None:
        pdf_path = _save_raw_uploaded_pdf(
            raw_pdf_bytes,
            cfg.circulars_dir,
            uploaded_pdf_name,
        )
        pdf_raw = raw_pdf_bytes
        pdf_hash = effective_pdf_sha256 or ""
        attachment_name = Path(uploaded_pdf_name or pdf_path.name).name
    else:
        pdf_path = generate_circular_pdf(
            draft,
            subject=clean_subject,
            body=clean_body,
            output_dir=cfg.circulars_dir,
            institution_name=cfg.institution_name,
            assets_dir=cfg.assets_dir,
            demo_mark=cfg.demo_mark,
        )
        pdf_raw = pdf_path.read_bytes()
        pdf_hash = hashlib.sha256(pdf_raw).hexdigest()
        attachment_name = pdf_path.name

    pdf_b64 = base64.b64encode(pdf_raw).decode("ascii")

    post_fn = request_fn or requests.post
    total = len(effective_recipients)
    completed = 0
    recipient_results: list[dict[str, Any]] = []

    batches = [
        effective_recipients[i : i + BATCH_SIZE]
        for i in range(0, total, BATCH_SIZE)
    ]

    for batch_idx, batch in enumerate(batches):
        if batch_idx > 0:
            sleep_fn(BATCH_DELAY_SECONDS)

        payload = _build_brevo_payload(
            sender_email=cfg.sender_email,
            sender_name=cfg.sender_name,
            recipients_batch=batch,
            subject=clean_subject,
            body=clean_body,
            pdf_b64=pdf_b64,
            pdf_filename=attachment_name,
            is_test=is_test,
        )
        ok, err_reason = _send_brevo_request(
            post_fn=post_fn,
            api_key=cfg.brevo_api_key,
            payload=payload,
        )

        if ok:
            for addr in batch:
                recipient_results.append(
                    {"email": addr, "status": "sent", "error_reason": None}
                )
            completed += len(batch)
            if progress_callback:
                progress_callback(completed, total)
        elif len(batch) == 1:
            recipient_results.append(
                {
                    "email": batch[0],
                    "status": "failed",
                    "error_reason": err_reason or "Brevo delivery failed",
                }
            )
            completed += 1
            if progress_callback:
                progress_callback(completed, total)
        else:
            logger.warning(
                "Brevo batch of %d failed (%s); retrying addresses individually.",
                len(batch),
                err_reason,
            )
            for addr in batch:
                single_payload = _build_brevo_payload(
                    sender_email=cfg.sender_email,
                    sender_name=cfg.sender_name,
                    recipients_batch=[addr],
                    subject=clean_subject,
                    body=clean_body,
                    pdf_b64=pdf_b64,
                    pdf_filename=attachment_name,
                    is_test=False,
                )
                single_ok, single_err = _send_brevo_request(
                    post_fn=post_fn,
                    api_key=cfg.brevo_api_key,
                    payload=single_payload,
                )
                recipient_results.append(
                    {
                        "email": addr,
                        "status": "sent" if single_ok else "failed",
                        "error_reason": None if single_ok else (single_err or "Brevo delivery failed"),
                    }
                )
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)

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
        pdf_hash=pdf_hash,
        pdf_name=attachment_name,
        departments=selected_departments,
        years=selected_years,
        is_uploaded=effective_is_uploaded,
        source_page=source_page,
    )
    clean_prefix = (cfg.ref_prefix or "").strip().strip("/")
    should_increment_serial = (
        not effective_is_uploaded
        and not is_test
        and sent_count > 0
        and bool(clean_prefix)
        and (draft is None or draft.ref_no.strip().startswith(clean_prefix))
    )
    if should_increment_serial:
        increment_ref_serial(cfg.db_path, _extract_issue_year(draft))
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
