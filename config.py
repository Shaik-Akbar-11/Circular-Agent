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
    gmail_address: str
    gmail_app_password: str = field(repr=False)
    approval_secret: str = field(repr=False)
    db_path: Path = Path("circular_agent.db")
    circulars_dir: Path = Path("circulars")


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

    gmail_address = os.getenv("GMAIL_ADDRESS", "").strip().lower()
    if not gmail_address:
        errors.append("GMAIL_ADDRESS is missing or empty.")
    elif not _is_valid_sender_email(gmail_address):
        errors.append("GMAIL_ADDRESS is not a valid email address.")

    raw_app_password = os.getenv("GMAIL_APP_PASSWORD", "")
    gmail_app_password = re.sub(r"\s+", "", raw_app_password)
    if not gmail_app_password:
        errors.append("GMAIL_APP_PASSWORD is missing or empty.")
    elif len(gmail_app_password) != 16:
        errors.append(
            "GMAIL_APP_PASSWORD must be exactly 16 characters after stripping spaces."
        )

    approval_secret = os.getenv("APPROVAL_SECRET", "").strip()
    if not approval_secret:
        approval_secret = _PROCESS_APPROVAL_SECRET

    db_path = Path(os.getenv("CIRCULAR_DB_PATH", "circular_agent.db").strip() or "circular_agent.db")
    circulars_dir = Path(os.getenv("CIRCULAR_OUTPUT_DIR", "circulars").strip() or "circulars")

    if errors:
        raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))

    logger.info(
        "Configuration loaded (model=%s, sender=%s, db=%s)",
        gemini_model,
        gmail_address,
        db_path,
    )
    return AppConfig(
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        gmail_address=gmail_address,
        gmail_app_password=gmail_app_password,
        approval_secret=approval_secret,
        db_path=db_path,
        circulars_dir=circulars_dir,
    )
