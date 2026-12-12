"""Email parsing/validation and SQLite persistence for Circular Agent."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"
)
_SEPARATOR_RE = re.compile(r"[\s,;]+")


@dataclass(frozen=True)
class ParseResult:
    """Result of parsing, normalizing, validating, and deduplicating emails."""

    valid: list[str]
    invalid: list[str]
    duplicate_count: int


def normalize_email(raw: str) -> str:
    """Normalize an email token by stripping outer whitespace/wrappers and lowercasing."""
    token = raw.strip()
    if len(token) >= 2 and (
        (token.startswith("<") and token.endswith(">"))
        or (token.startswith('"') and token.endswith('"'))
        or (token.startswith("'") and token.endswith("'"))
    ):
        token = token[1:-1].strip()
    return token.lower()


def is_valid_email(email: str) -> bool:
    """Return True if the normalized email string passes syntax checks."""
    if not email or len(email) > 254 or ".." in email:
        return False
    local, _, domain = email.partition("@")
    if not local or not domain or len(local) > 64:
        return False
    if local.startswith(".") or local.endswith("."):
        return False
    return bool(EMAIL_REGEX.match(email))


def _dedupe_and_classify(tokens: list[str]) -> ParseResult:
    valid: list[str] = []
    invalid: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()
    duplicate_count = 0

    for raw in tokens:
        cleaned = normalize_email(raw)
        if not cleaned:
            continue
        if is_valid_email(cleaned):
            if cleaned in seen_valid:
                duplicate_count += 1
            else:
                seen_valid.add(cleaned)
                valid.append(cleaned)
        else:
            if cleaned not in seen_invalid:
                seen_invalid.add(cleaned)
                invalid.append(raw.strip())

    return ParseResult(valid=valid, invalid=invalid, duplicate_count=duplicate_count)


def parse_emails(text: str) -> ParseResult:
    """Parse pasted emails separated by commas, spaces, semicolons, or newlines."""
    if not text or not text.strip():
        return ParseResult(valid=[], invalid=[], duplicate_count=0)
    tokens = [part for part in _SEPARATOR_RE.split(text.strip()) if part]
    return _dedupe_and_classify(tokens)


def parse_csv_emails(data: str | bytes) -> ParseResult:
    """Extract, validate, normalize, and deduplicate emails from CSV content."""
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
    else:
        text = data.lstrip("\ufeff")

    if not text.strip():
        return ParseResult(valid=[], invalid=[], duplicate_count=0)

    tokens: list[str] = []
    reader = csv.reader(io.StringIO(text))
    for row in reader:
        for cell in row:
            stripped = cell.strip()
            if not stripped:
                continue
            if "@" in stripped and _SEPARATOR_RE.search(stripped):
                tokens.extend(part for part in _SEPARATOR_RE.split(stripped) if part)
            else:
                tokens.append(stripped)

    return _dedupe_and_classify(tokens)


def parse_excel_emails(data: bytes) -> ParseResult:
    """Extract, validate, normalize, and deduplicate emails from an Excel (.xlsx/.xlsm) file."""
    if not data:
        return ParseResult(valid=[], invalid=[], duplicate_count=0)

    import openpyxl

    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise ValueError(f"Could not read Excel workbook: {exc}") from exc

    tokens: list[str] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            for row in ws.iter_rows(values_only=True):
                for cell in row:
                    if cell is None:
                        continue
                    stripped = str(cell).strip()
                    if not stripped:
                        continue
                    if "@" in stripped and _SEPARATOR_RE.search(stripped):
                        tokens.extend(
                            part for part in _SEPARATOR_RE.split(stripped) if part
                        )
                    else:
                        tokens.append(stripped)
    finally:
        wb.close()

    return _dedupe_and_classify(tokens)


def parse_recipient_file(data: bytes, filename: str) -> ParseResult:
    """Parse recipient emails from Excel (.xlsx/.xlsm), CSV (.csv), or text (.txt) uploads."""
    lower = (filename or "").strip().lower()
    if lower.endswith((".xlsx", ".xlsm")):
        return parse_excel_emails(data)
    if lower.endswith(".csv"):
        return parse_csv_emails(data)
    if lower.endswith(".txt"):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
        return parse_emails(text)
    if lower.endswith(".xls"):
        raise ValueError(
            "Legacy .xls binary format is not supported. Please save the file as .xlsx, .csv, or .txt."
        )
    raise ValueError(
        "Unsupported file type. Please upload an Excel (.xlsx), CSV (.csv), or text (.txt) file."
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a short-lived SQLite connection safe for Streamlit reruns."""
    path = Path(db_path)
    if path.parent and str(path.parent) != ".":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str) -> None:
    """Create database tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS recipients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS group_members (
                group_id INTEGER NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
                recipient_id INTEGER NOT NULL REFERENCES recipients(id) ON DELETE CASCADE,
                PRIMARY KEY (group_id, recipient_id)
            );

            CREATE TABLE IF NOT EXISTS send_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                recipient_count INTEGER NOT NULL,
                sent_count INTEGER NOT NULL,
                failed_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                is_test INTEGER NOT NULL,
                pdf_path TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS send_recipients_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                send_id INTEGER NOT NULL REFERENCES send_history(id) ON DELETE CASCADE,
                email TEXT NOT NULL,
                status TEXT NOT NULL,
                error_reason TEXT
            );

            CREATE TABLE IF NOT EXISTS app_session (
                session_key TEXT PRIMARY KEY,
                messages_json TEXT NOT NULL,
                display_messages_json TEXT NOT NULL,
                draft_subject TEXT NOT NULL,
                draft_body TEXT NOT NULL,
                selected_groups_json TEXT NOT NULL,
                extra_recipients_text TEXT NOT NULL,
                pending_question TEXT,
                pending_tool_state_json TEXT,
                pending_send_ready INTEGER NOT NULL DEFAULT 0,
                test_mode INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS used_tokens (
                token_id TEXT PRIMARY KEY,
                used_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ref_counters (
                year INTEGER PRIMARY KEY,
                last_serial INTEGER NOT NULL
            );
            """
        )


def create_group(db_path: Path | str, name: str) -> int:
    """Create a recipient group; raises ValueError if blank or duplicate."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Group name cannot be empty.")
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM groups WHERE LOWER(name) = LOWER(?)", (clean_name,)
        ).fetchone()
        if existing is not None:
            raise ValueError(f"Group '{clean_name}' already exists.")
        cur = conn.execute(
            "INSERT INTO groups (name, created_at) VALUES (?, ?)",
            (clean_name, _utc_now_iso()),
        )
        return int(cur.lastrowid)


def get_or_create_group(db_path: Path | str, name: str) -> tuple[int, str]:
    """Fetch existing group (case-insensitive) or create it; returns (id, canonical_name)."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Group name cannot be empty.")
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name FROM groups WHERE LOWER(name) = LOWER(?)", (clean_name,)
        ).fetchone()
        if row is not None:
            return int(row["id"]), str(row["name"])
        cur = conn.execute(
            "INSERT INTO groups (name, created_at) VALUES (?, ?)",
            (clean_name, _utc_now_iso()),
        )
        return int(cur.lastrowid), clean_name


def rename_group(db_path: Path | str, group_id: int, new_name: str) -> None:
    """Rename a group by ID."""
    clean_name = new_name.strip()
    if not clean_name:
        raise ValueError("Group name cannot be empty.")
    with get_connection(db_path) as conn:
        conflict = conn.execute(
            "SELECT id FROM groups WHERE LOWER(name) = LOWER(?) AND id != ?",
            (clean_name, group_id),
        ).fetchone()
        if conflict is not None:
            raise ValueError(f"Group '{clean_name}' already exists.")
        cur = conn.execute(
            "UPDATE groups SET name = ? WHERE id = ?", (clean_name, group_id)
        )
        if cur.rowcount == 0:
            raise ValueError(f"Group id {group_id} not found.")


def delete_group(db_path: Path | str, group_id: int) -> None:
    """Delete a group by ID (memberships cascade)."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM groups WHERE id = ?", (group_id,))


def list_groups(db_path: Path | str) -> list[dict[str, Any]]:
    """Return all groups with member counts ordered alphabetically."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT g.id, g.name, g.created_at, COUNT(gm.recipient_id) AS member_count
            FROM groups g
            LEFT JOIN group_members gm ON gm.group_id = g.id
            GROUP BY g.id, g.name, g.created_at
            ORDER BY LOWER(g.name) ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def add_recipients(
    db_path: Path | str,
    emails: list[str],
    group_name: str | None = None,
    group_id: int | None = None,
) -> dict[str, Any]:
    """Validate, normalize, store emails, and optionally assign them to a group."""
    parsed = _dedupe_and_classify(emails)
    now = _utc_now_iso()
    added_count = 0
    linked_count = 0
    resolved_group_name: str | None = None

    with get_connection(db_path) as conn:
        target_group_id: int | None = None
        if group_id is not None:
            row = conn.execute(
                "SELECT id, name FROM groups WHERE id = ?", (group_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Group id {group_id} not found.")
            target_group_id = int(row["id"])
            resolved_group_name = str(row["name"])
        elif group_name is not None and group_name.strip():
            clean = group_name.strip()
            row = conn.execute(
                "SELECT id, name FROM groups WHERE LOWER(name) = LOWER(?)", (clean,)
            ).fetchone()
            if row is None:
                cur = conn.execute(
                    "INSERT INTO groups (name, created_at) VALUES (?, ?)",
                    (clean, now),
                )
                target_group_id = int(cur.lastrowid)
                resolved_group_name = clean
            else:
                target_group_id = int(row["id"])
                resolved_group_name = str(row["name"])

        for email in parsed.valid:
            cur = conn.execute(
                "INSERT OR IGNORE INTO recipients (email, created_at) VALUES (?, ?)",
                (email, now),
            )
            if cur.rowcount == 1:
                added_count += 1
            if target_group_id is not None:
                rec_row = conn.execute(
                    "SELECT id FROM recipients WHERE email = ?", (email,)
                ).fetchone()
                if rec_row is not None:
                    link_cur = conn.execute(
                        "INSERT OR IGNORE INTO group_members (group_id, recipient_id) VALUES (?, ?)",
                        (target_group_id, int(rec_row["id"])),
                    )
                    if link_cur.rowcount == 1:
                        linked_count += 1

    return {
        "valid_count": len(parsed.valid),
        "added_count": added_count,
        "linked_count": linked_count,
        "duplicate_count": parsed.duplicate_count,
        "invalid": parsed.invalid,
        "group_name": resolved_group_name,
    }


def get_group_recipients(
    db_path: Path | str, group_name: str
) -> tuple[str | None, list[str]]:
    """Return (canonical_group_name, emails) for a group (case-insensitive)."""
    clean = group_name.strip()
    if not clean:
        return None, []
    with get_connection(db_path) as conn:
        grp = conn.execute(
            "SELECT id, name FROM groups WHERE LOWER(name) = LOWER(?)", (clean,)
        ).fetchone()
        if grp is None:
            return None, []
        rows = conn.execute(
            """
            SELECT r.email
            FROM recipients r
            JOIN group_members gm ON gm.recipient_id = r.id
            WHERE gm.group_id = ?
            ORDER BY r.email ASC
            """,
            (int(grp["id"]),),
        ).fetchall()
        return str(grp["name"]), [str(r["email"]) for r in rows]


def get_recipients_for_groups(
    db_path: Path | str, group_names: list[str]
) -> list[str]:
    """Return unique sorted emails across all named groups (case-insensitive)."""
    clean_names = [g.strip().lower() for g in group_names if g and g.strip()]
    if not clean_names:
        return []
    placeholders = ",".join("?" for _ in clean_names)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT DISTINCT r.email
            FROM recipients r
            JOIN group_members gm ON gm.recipient_id = r.id
            JOIN groups g ON g.id = gm.group_id
            WHERE LOWER(g.name) IN ({placeholders})
            ORDER BY r.email ASC
            """,
            tuple(clean_names),
        ).fetchall()
        return [str(r["email"]) for r in rows]


def list_recipients(
    db_path: Path | str,
    *,
    search: str = "",
    group_id: int | None = None,
) -> list[dict[str, Any]]:
    """List recipients filtered by optional search query and/or group ID."""
    like_query = f"%{search.strip().lower()}%"
    with get_connection(db_path) as conn:
        if group_id is not None:
            rows = conn.execute(
                """
                SELECT r.id, r.email, r.created_at
                FROM recipients r
                JOIN group_members gm ON gm.recipient_id = r.id
                WHERE gm.group_id = ? AND r.email LIKE ?
                ORDER BY r.email ASC
                """,
                (group_id, like_query),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.id, r.email, r.created_at
                FROM recipients r
                WHERE r.email LIKE ?
                ORDER BY r.email ASC
                """,
                (like_query,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            rid = int(row["id"])
            grp_rows = conn.execute(
                """
                SELECT g.id, g.name
                FROM groups g
                JOIN group_members gm ON gm.group_id = g.id
                WHERE gm.recipient_id = ?
                ORDER BY LOWER(g.name) ASC
                """,
                (rid,),
            ).fetchall()
            results.append(
                {
                    "id": rid,
                    "email": str(row["email"]),
                    "created_at": str(row["created_at"]),
                    "groups": [{"id": int(g["id"]), "name": str(g["name"])} for g in grp_rows],
                }
            )
        return results


def update_recipient_email(
    db_path: Path | str, recipient_id: int, new_email: str
) -> str:
    """Validate, normalize, and update a recipient's email address."""
    normalized = normalize_email(new_email)
    if not is_valid_email(normalized):
        raise ValueError(f"Invalid email address: {new_email}")

    with get_connection(db_path) as conn:
        current = conn.execute(
            "SELECT id FROM recipients WHERE id = ?", (recipient_id,)
        ).fetchone()
        if current is None:
            raise ValueError(f"Recipient id {recipient_id} not found.")

        existing = conn.execute(
            "SELECT id FROM recipients WHERE email = ? AND id != ?",
            (normalized, recipient_id),
        ).fetchone()
        if existing is not None:
            target_id = int(existing["id"])
            conn.execute(
                """
                INSERT OR IGNORE INTO group_members (group_id, recipient_id)
                SELECT group_id, ? FROM group_members WHERE recipient_id = ?
                """,
                (target_id, recipient_id),
            )
            conn.execute("DELETE FROM recipients WHERE id = ?", (recipient_id,))
        else:
            conn.execute(
                "UPDATE recipients SET email = ? WHERE id = ?",
                (normalized, recipient_id),
            )
    return normalized


def delete_recipient(db_path: Path | str, recipient_id: int) -> None:
    """Delete a recipient and all their group memberships."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM recipients WHERE id = ?", (recipient_id,))


def remove_recipient_from_group(
    db_path: Path | str, recipient_id: int, group_id: int
) -> None:
    """Remove a recipient from a specific group without deleting the recipient globally."""
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM group_members WHERE recipient_id = ? AND group_id = ?",
            (recipient_id, group_id),
        )


def assign_recipient_to_group(
    db_path: Path | str, recipient_id: int, group_id: int
) -> None:
    """Assign an existing recipient to an existing group."""
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO group_members (group_id, recipient_id) VALUES (?, ?)",
            (group_id, recipient_id),
        )


def get_total_recipient_count(db_path: Path | str) -> int:
    """Return total unique saved recipients."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM recipients").fetchone()
        return int(row["cnt"]) if row is not None else 0


def record_send(
    db_path: Path | str,
    *,
    subject: str,
    body: str,
    recipient_count: int,
    sent_count: int,
    failed_count: int,
    status: str,
    is_test: bool,
    pdf_path: str,
    recipient_results: list[dict[str, Any]],
    timestamp: str | None = None,
) -> int:
    """Record a send event and per-recipient outcomes; returns send_id."""
    ts = timestamp or _utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO send_history (
                timestamp, subject, body, recipient_count,
                sent_count, failed_count, status, is_test, pdf_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                subject,
                body,
                recipient_count,
                sent_count,
                failed_count,
                status,
                1 if is_test else 0,
                pdf_path,
            ),
        )
        send_id = int(cur.lastrowid)
        for item in recipient_results:
            conn.execute(
                """
                INSERT INTO send_recipients_log (send_id, email, status, error_reason)
                VALUES (?, ?, ?, ?)
                """,
                (
                    send_id,
                    str(item["email"]),
                    str(item["status"]),
                    item.get("error_reason"),
                ),
            )
        return send_id


def get_send_history(db_path: Path | str, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent send_history rows ordered newest-first."""
    safe_limit = max(1, min(int(limit), 200))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, subject, body, recipient_count,
                   sent_count, failed_count, status, is_test, pdf_path
            FROM send_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_test"] = bool(item["is_test"])
            results.append(item)
        return results


def get_send_recipients_log(
    db_path: Path | str, send_id: int
) -> list[dict[str, Any]]:
    """Return per-recipient delivery log rows for a given send_id."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, send_id, email, status, error_reason
            FROM send_recipients_log
            WHERE send_id = ?
            ORDER BY id ASC
            """,
            (send_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_sent_count_last_24h(
    db_path: Path | str, now: datetime | None = None
) -> int:
    """Sum sent_count across send_history entries within the last 24 hours."""
    ref_now = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
    cutoff = ref_now - timedelta(hours=24)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT timestamp, sent_count FROM send_history"
        ).fetchall()
    total = 0
    for row in rows:
        dt = _parse_iso_utc(str(row["timestamp"]))
        if dt is not None and cutoff <= dt <= ref_now:
            total += int(row["sent_count"])
    return total


def consume_token(db_path: Path | str, token_id: str) -> bool:
    """Atomically mark an approval token as consumed; returns False if already used."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO used_tokens (token_id, used_at) VALUES (?, ?)",
            (token_id, _utc_now_iso()),
        )
        return cur.rowcount == 1


def get_next_ref_serial(db_path: Path | str, year: int) -> int:
    """Return the next 1-based reference serial for *year* without incrementing it."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT last_serial FROM ref_counters WHERE year = ?",
            (int(year),),
        ).fetchone()
    if row is None:
        return 1
    return int(row["last_serial"]) + 1


def increment_ref_serial(db_path: Path | str, year: int) -> int:
    """Increment and return the persisted reference serial for *year*."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ref_counters(year, last_serial)
            VALUES (?, 1)
            ON CONFLICT(year) DO UPDATE SET last_serial = last_serial + 1
            """,
            (int(year),),
        )
        row = conn.execute(
            "SELECT last_serial FROM ref_counters WHERE year = ?",
            (int(year),),
        ).fetchone()
    return int(row["last_serial"]) if row else 1


def peek_default_ref_no(
    db_path: Path | str,
    ref_prefix: str,
    year: int | None = None,
) -> str:
    """Return the proposed reference number ``<REF_PREFIX>/<year>/<next serial>``."""
    prefix = (ref_prefix or "").strip().strip("/")
    if not prefix:
        return ""
    target_year = int(year) if year is not None else datetime.now().year
    serial = get_next_ref_serial(db_path, target_year)
    return f"{prefix}/{target_year}/{serial}"


def _encode_draft_body_field(state: dict[str, Any]) -> str:
    """Serialize structured draft details when present, otherwise plain draft_body."""
    details = state.get("draft_details")
    if isinstance(details, dict) and details:
        payload = {"__circular_draft_v2__": True, **details}
        return json.dumps(payload)
    return str(state.get("draft_body", ""))


def _decode_draft_body_field(raw_body: str) -> tuple[str, dict[str, Any] | None]:
    """Decode structured draft details from app_session.draft_body if present."""
    if raw_body.startswith("{"):
        try:
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict) and parsed.get("__circular_draft_v2__"):
                details = {
                    k: v for k, v in parsed.items() if k != "__circular_draft_v2__"
                }
                paragraphs = details.get("paragraphs") or []
                plain_body = (
                    "\n\n".join(str(p) for p in paragraphs)
                    if isinstance(paragraphs, list)
                    else str(details.get("body", ""))
                )
                return plain_body, details
        except json.JSONDecodeError:
            pass
    return raw_body, None


def save_session_state(
    db_path: Path | str, state: dict[str, Any], session_key: str = "default"
) -> None:
    """Persist UI/agent session state to SQLite so browser refreshes restore it."""
    encoded_draft_body = _encode_draft_body_field(state)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_session (
                session_key, messages_json, display_messages_json,
                draft_subject, draft_body, selected_groups_json,
                extra_recipients_text, pending_question,
                pending_tool_state_json, pending_send_ready,
                test_mode, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_key) DO UPDATE SET
                messages_json = excluded.messages_json,
                display_messages_json = excluded.display_messages_json,
                draft_subject = excluded.draft_subject,
                draft_body = excluded.draft_body,
                selected_groups_json = excluded.selected_groups_json,
                extra_recipients_text = excluded.extra_recipients_text,
                pending_question = excluded.pending_question,
                pending_tool_state_json = excluded.pending_tool_state_json,
                pending_send_ready = excluded.pending_send_ready,
                test_mode = excluded.test_mode,
                updated_at = excluded.updated_at
            """,
            (
                session_key,
                json.dumps(state.get("messages", [])),
                json.dumps(state.get("display_messages", [])),
                str(state.get("draft_subject", "")),
                encoded_draft_body,
                json.dumps(state.get("selected_groups", [])),
                str(state.get("extra_recipients_text", "")),
                state.get("pending_question"),
                json.dumps(state.get("pending_tool_state"))
                if state.get("pending_tool_state") is not None
                else None,
                1 if state.get("pending_send_ready") else 0,
                1 if state.get("test_mode", True) else 0,
                _utc_now_iso(),
            ),
        )


def load_session_state(
    db_path: Path | str, session_key: str = "default"
) -> dict[str, Any] | None:
    """Restore persisted session state from SQLite, or None if not saved."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM app_session WHERE session_key = ?", (session_key,)
        ).fetchone()
        if row is None:
            return None
        pending_tool_raw = row["pending_tool_state_json"]
        plain_body, draft_details = _decode_draft_body_field(str(row["draft_body"]))
        return {
            "messages": json.loads(row["messages_json"]),
            "display_messages": json.loads(row["display_messages_json"]),
            "draft_subject": str(row["draft_subject"]),
            "draft_body": plain_body,
            "draft_details": draft_details,
            "selected_groups": json.loads(row["selected_groups_json"]),
            "extra_recipients_text": str(row["extra_recipients_text"]),
            "pending_question": row["pending_question"],
            "pending_tool_state": json.loads(pending_tool_raw) if pending_tool_raw else None,
            "pending_send_ready": bool(row["pending_send_ready"]),
            "test_mode": bool(row["test_mode"]),
            "updated_at": str(row["updated_at"]),
        }


def clear_session_state(db_path: Path | str, session_key: str = "default") -> None:
    """Delete persisted session state for 'New circular'."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM app_session WHERE session_key = ?", (session_key,))
