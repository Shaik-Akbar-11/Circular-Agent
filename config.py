"""Application configuration loading and startup validation."""

from __future__ import annotations

import logging
import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_SENDER_NAME = "Circular Agent"
DEFAULT_INSTITUTION_NAME = "ADITYA UNIVERSITY"
_EMAIL_CHECK_RE = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"
)

# Generated once per Python process if APPROVAL_SECRET is omitted from env.
_PROCESS_APPROVAL_SECRET: str = secrets.token_hex(32)


class ConfigError(ValueError):
    """Raised when required environment configuration is missing or malformed."""


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration for Circular Agent."""

    gemini_api_key: str = field(repr=False)
    gemini_model: str
    brevo_api_key: str = field(repr=False)
    sender_email: str
    sender_name: str = DEFAULT_SENDER_NAME
    institution_name: str = DEFAULT_INSTITUTION_NAME
    ref_prefix: str = ""
    approval_secret: str = field(repr=False, default="")
    db_path: Path = Path("circular_agent.db")
    circulars_dir: Path = Path("circulars")
    assets_dir: Path = Path(__file__).resolve().parent / "assets"
    demo_mark: bool = True

    @property
    def gmail_address(self) -> str:
        """Backward-compatible alias for the configured sender email."""
        return self.sender_email


def _is_valid_sender_email(email: str) -> bool:
    if not email or len(email) > 254 or ".." in email:
        return False
    return bool(_EMAIL_CHECK_RE.match(email))


def load_config(
    env_path: str | Path | None = None,
    *,
    load_dotenv_file: bool = True,
) -> AppConfig:
    """Load and validate environment configuration.

    Raises:
        ConfigError: If any required variable is missing or malformed.
    """
    if load_dotenv_file:
        if env_path is not None:
            load_dotenv(dotenv_path=Path(env_path), override=False)
        else:
            load_dotenv(override=False)

    errors: list[str] = []

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_api_key:
        errors.append("GEMINI_API_KEY is missing or empty.")

    gemini_model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL

    brevo_api_key = os.getenv("BREVO_API_KEY", "").strip().strip('"').strip("'")
    if not brevo_api_key:
        errors.append("BREVO_API_KEY is missing or empty.")
    elif brevo_api_key.startswith("xsmtpsib-"):
        errors.append(
            "BREVO_API_KEY appears to be a Brevo SMTP key (xsmtpsib-...). "
            "Use a Brevo v3 API key (xkeysib-...) from Brevo -> SMTP & API -> API Keys."
        )

    brevo_sender = os.getenv("BREVO_SENDER_EMAIL", "").strip().lower()
    legacy_sender = os.getenv("GMAIL_ADDRESS", "").strip().lower()
    sender_email = brevo_sender or legacy_sender
    if not sender_email:
        errors.append(
            "BREVO_SENDER_EMAIL (or fallback GMAIL_ADDRESS) is missing or empty."
        )
    elif not _is_valid_sender_email(sender_email):
        source_name = "BREVO_SENDER_EMAIL" if brevo_sender else "GMAIL_ADDRESS"
        errors.append(f"{source_name} is not a valid email address.")

    sender_name = os.getenv("BREVO_SENDER_NAME", "").strip() or DEFAULT_SENDER_NAME
    institution_name = os.getenv("INSTITUTION_NAME", "").strip() or DEFAULT_INSTITUTION_NAME
    ref_prefix = os.getenv("REF_PREFIX", "").strip().rstrip("/")

    approval_secret = os.getenv("APPROVAL_SECRET", "").strip()
    if not approval_secret:
        approval_secret = _PROCESS_APPROVAL_SECRET

    db_path = Path(
        os.getenv("CIRCULAR_DB_PATH", "circular_agent.db").strip() or "circular_agent.db"
    )
    circulars_dir = Path(
        os.getenv("CIRCULAR_OUTPUT_DIR", "circulars").strip() or "circulars"
    )
    assets_dir = Path(
        os.getenv("CIRCULAR_ASSETS_DIR", "").strip()
        or str(Path(__file__).resolve().parent / "assets")
    )
    has_signing_assets = (
        (assets_dir / "signature.png").is_file()
        or (assets_dir / "stamp.png").is_file()
    )
    demo_mark_raw = os.getenv("DEMO_MARK", "").strip().lower()
    if demo_mark_raw:
        demo_mark = demo_mark_raw in {"1", "true", "yes", "on"}
    else:
        demo_mark = not has_signing_assets

    if errors:
        raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))

    logger.info(
        "Configuration loaded (model=%s, sender=%s, institution=%s, db=%s)",
        gemini_model,
        sender_email,
        institution_name,
        db_path,
    )
    return AppConfig(
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        brevo_api_key=brevo_api_key,
        sender_email=sender_email,
        sender_name=sender_name,
        institution_name=institution_name,
        ref_prefix=ref_prefix,
        approval_secret=approval_secret,
        db_path=db_path,
        circulars_dir=circulars_dir,
        assets_dir=assets_dir,
        demo_mark=demo_mark,
    )
