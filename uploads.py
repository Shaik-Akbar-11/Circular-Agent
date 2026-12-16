"""In-memory multi-format recipient mail parser and uploaded PDF validator."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as DefusedET
from docx import Document as DocxDocument
import openpyxl
from pypdf import PdfReader
import pypdfium2 as pdfium
import xlrd

MAX_MAILS_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_ZIP_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB zip-bomb limit
MAX_MAILS_ROWS = 20_000
HEADER_SCAN_ROWS = 15

MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 10

ALLOWED_MAIL_EXTENSIONS = (".xlsx", ".xls", ".csv", ".tsv", ".txt", ".json", ".docx", ".pdf")

_EMAIL_RE = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"
)
_EMAIL_EXTRACT_RE = re.compile(
    r"[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+"
)
_ANY_AT_TOKEN_RE = re.compile(r"\S*@\S*")

DEFAULT_DEPT_ALIASES: dict[str, str] = {
    "it": "IT",
    "infotech": "IT",
    "informationtechnology": "IT",
    "btechit": "IT",
    "cse": "CSE",
    "cs": "CSE",
    "computerscience": "CSE",
    "computerscienceandengineering": "CSE",
    "computerscienceengineering": "CSE",
    "ece": "ECE",
    "electronicsandcommunication": "ECE",
    "electronicsandcommunicationengineering": "ECE",
    "eee": "EEE",
    "electricalandelectronics": "EEE",
    "electricalandelectronicsengineering": "EEE",
    "mech": "MECH",
    "me": "MECH",
    "mechanical": "MECH",
    "mechanicalengineering": "MECH",
    "civil": "CIVIL",
    "ce": "CIVIL",
    "civilengineering": "CIVIL",
    "aiml": "AIML",
    "csm": "AIML",
    "artificialintelligenceandmachinelearning": "AIML",
    "aids": "AIDS",
    "csd": "AIDS",
    "artificialintelligenceanddatascience": "AIDS",
    "ds": "DS",
    "datascience": "DS",
    "csds": "DS",
    "cybersecurity": "CYBER",
    "csc": "CYBER",
    "iot": "IOT",
    "mba": "MBA",
    "mca": "MCA",
    "bba": "BBA",
    "bca": "BCA",
    "faculty": "Faculty",
    "staff": "Staff",
}

_EMAIL_HEADERS = {
    "email",
    "emailid",
    "emailaddress",
    "mail",
    "mailid",
    "gmail",
    "gmailid",
    "studentemail",
    "officialemail",
}
_DEPT_HEADERS = {"department", "dept", "branch", "course", "stream"}
_YEAR_HEADERS = {"year", "yr", "batch", "class", "yearofstudy"}
_NAME_HEADERS = {"name", "studentname", "fullname"}

_YEAR_ORDINALS: dict[str, str] = {
    "1": "1st year",
    "1st": "1st year",
    "i": "1st year",
    "first": "1st year",
    "1styear": "1st year",
    "iyear": "1st year",
    "firstyear": "1st year",
    "year1": "1st year",
    "2": "2nd year",
    "2nd": "2nd year",
    "ii": "2nd year",
    "second": "2nd year",
    "2ndyear": "2nd year",
    "iiyear": "2nd year",
    "secondyear": "2nd year",
    "year2": "2nd year",
    "3": "3rd year",
    "3rd": "3rd year",
    "iii": "3rd year",
    "third": "3rd year",
    "3rdyear": "3rd year",
    "iiiyear": "3rd year",
    "thirdyear": "3rd year",
    "year3": "3rd year",
    "4": "4th year",
    "4th": "4th year",
    "iv": "4th year",
    "fourth": "4th year",
    "4thyear": "4th year",
    "ivyear": "4th year",
    "fourthyear": "4th year",
    "year4": "4th year",
}

_ALL_EMAILS_LABEL = "All emails in this file"
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"
_ZIP_EMPTY_MAGIC = b"PK\x05\x06"


def load_department_aliases(
    defaults_path: Path | str | None = None,
) -> dict[str, str]:
    """Load default department aliases merged with optional circular_defaults.json overrides."""
    aliases = dict(DEFAULT_DEPT_ALIASES)
    target = (
        Path(defaults_path)
        if defaults_path is not None
        else Path(__file__).resolve().parent / "circular_defaults.json"
    )
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            custom = raw.get("department_aliases") if isinstance(raw, dict) else None
            if isinstance(custom, dict):
                for key, val in custom.items():
                    norm_k = _compact_key(str(key))
                    if norm_k and str(val).strip():
                        aliases[norm_k] = str(val).strip()
        except Exception:  # noqa: BLE001
            pass
    return aliases


def _compact_key(value: str) -> str:
    """Lowercase and strip spaces, punctuation, and symbols for header/alias matching."""
    return re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())


def escape_cell_text(value: Any) -> str:
    """Escape cell values safely for display without executing markup."""
    raw = str(value if value is not None else "").strip()
    return html.escape(raw, quote=True)


def _clean_cell_str(value: Any) -> str:
    """Convert any spreadsheet cell value to a trimmed plain string."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def normalize_email_cell(raw: str) -> str:
    """Normalize a single email token cleanly."""
    return raw.strip().strip("<>\"'(),;[]").lower()


def is_valid_email_cell(email: str) -> bool:
    """Validate normalized email format."""
    if not email or len(email) > 254 or ".." in email:
        return False
    local, _, _ = email.partition("@")
    if not local or local.startswith(".") or local.endswith("."):
        return False
    return bool(_EMAIL_RE.match(email))


def normalize_department(
    raw: Any, aliases: dict[str, str] | None = None
) -> str:
    """Normalize department names via configurable alias map."""
    text = _clean_cell_str(raw)
    if not text:
        return "Not specified"
    active_aliases = aliases or load_department_aliases()
    compact = _compact_key(text)
    if compact in active_aliases:
        return active_aliases[compact]
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= 6 and cleaned.replace("&", "").isalpha():
        return cleaned.upper()
    return cleaned


def normalize_year(raw: Any) -> str:
    """Normalize student year / batch values into canonical labels."""
    text = _clean_cell_str(raw)
    if not text:
        return "Not specified"
    compact = _compact_key(text)
    if compact in _YEAR_ORDINALS:
        return _YEAR_ORDINALS[compact]
    if re.fullmatch(r"\d{4}", text):
        return f"Batch {text}"
    m = re.fullmatch(r"batch\s*(\d{4})", text, flags=re.IGNORECASE)
    if m:
        return f"Batch {m.group(1)}"
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class ParsedMailRow:
    """One validated recipient row read in-memory from an uploaded file."""

    email: str
    department: str
    year: str
    name: str = ""


@dataclass
class ParsedMailsFile:
    """Result of parsing any supported mail list file in memory."""

    filename: str
    rows: list[ParsedMailRow] = field(default_factory=list)
    departments: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    has_department: bool = False
    has_year: bool = False
    only_emails_mode: bool = False
    invalid_count: int = 0
    duplicate_count: int = 0
    needs_email_mapping: bool = False
    auto_detect_reason: str = ""
    available_columns: list[str] = field(default_factory=list)
    sheet_names: list[str] = field(default_factory=list)


def _check_text_not_binary(data: bytes) -> None:
    """Reject binary files (PDF/ZIP/OLE/images/null bytes) disguised as text formats."""
    head = data.lstrip()[:16]
    if (
        head.startswith(b"%PDF-")
        or head.startswith(_ZIP_MAGIC)
        or head.startswith(_OLE2_MAGIC)
        or head.startswith(b"\x89PNG")
        or head.startswith(b"\xff\xd8\xff")
        or b"\x00" in data[:4096]
    ):
        raise ValueError("File signature does not match a plain-text format.")


def _validate_zip_office_container(data: bytes, expected_member: str, label: str) -> None:
    """Verify ZIP signature, enforce 50 MB decompressed limit, and defuse all XML parts."""
    if not (data.startswith(_ZIP_MAGIC) or data.startswith(_ZIP_EMPTY_MAGIC)):
        raise ValueError(f"Invalid {label} file: signature does not match a ZIP/Office container.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(data), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Corrupted {label} archive: {exc}") from exc

    with zf:
        names = zf.namelist()
        if expected_member not in names:
            raise ValueError(
                f"Invalid {label} file: missing required structure '{expected_member}'."
            )

        total_uncompressed = 0
        for info in zf.infolist():
            if info.file_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"{label} file exceeds the 50 MB uncompressed safety limit (zip bomb protection)."
                )
            with zf.open(info, "r") as member_fp:
                chunks: list[bytes] = []
                member_bytes = 0
                while True:
                    chunk = member_fp.read(65536)
                    if not chunk:
                        break
                    member_bytes += len(chunk)
                    total_uncompressed += len(chunk)
                    if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                        raise ValueError(
                            f"{label} file exceeds the 50 MB uncompressed safety limit (zip bomb protection)."
                        )
                    if info.filename.lower().endswith((".xml", ".rels")):
                        chunks.append(chunk)

                if chunks:
                    xml_data = b"".join(chunks)
                    try:
                        DefusedET.fromstring(xml_data)
                    except Exception as exc:  # noqa: BLE001
                        raise ValueError(
                            f"Unsafe or malformed XML inside {label} file: {exc}"
                        ) from exc


def _extract_xlsx_grids(data: bytes) -> list[tuple[str, list[list[str]]]]:
    _validate_zip_office_container(data, "xl/workbook.xml", "Excel (.xlsx)")
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not read Excel workbook: {exc}") from exc

    sheets: list[tuple[str, list[list[str]]]] = []
    total_rows = 0
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            grid: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                total_rows += 1
                if total_rows > MAX_MAILS_ROWS:
                    raise ValueError(
                        f"File exceeds maximum limit of {MAX_MAILS_ROWS:,} rows."
                    )
                grid.append([_clean_cell_str(cell) for cell in row])
            sheets.append((str(name), grid))
    finally:
        wb.close()
    return sheets


def _extract_xls_grids(data: bytes) -> list[tuple[str, list[list[str]]]]:
    if not data.startswith(_OLE2_MAGIC):
        raise ValueError("Invalid .xls file: file signature does not match an Excel 97-2003 workbook.")
    try:
        book = xlrd.open_workbook(file_contents=data)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not read .xls workbook: {exc}") from exc

    sheets: list[tuple[str, list[list[str]]]] = []
    total_rows = 0
    for sheet in book.sheets():
        grid: list[list[str]] = []
        for r_idx in range(sheet.nrows):
            total_rows += 1
            if total_rows > MAX_MAILS_ROWS:
                raise ValueError(
                    f"File exceeds maximum limit of {MAX_MAILS_ROWS:,} rows."
                )
            grid.append(
                [_clean_cell_str(sheet.cell_value(r_idx, c_idx)) for c_idx in range(sheet.ncols)]
            )
        sheets.append((str(sheet.name), grid))
    return sheets


def _extract_delimited_grid(data: bytes, delimiter: str) -> list[tuple[str, list[list[str]]]]:
    _check_text_not_binary(data)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1", errors="replace")
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    grid: list[list[str]] = []
    for idx, row in enumerate(reader, start=1):
        if idx > MAX_MAILS_ROWS:
            raise ValueError(f"File exceeds maximum limit of {MAX_MAILS_ROWS:,} rows.")
        grid.append([_clean_cell_str(cell) for cell in row])
    return [("Sheet1", grid)]


def _extract_docx_content(data: bytes) -> tuple[list[tuple[str, list[list[str]]]], list[str]]:
    _validate_zip_office_container(data, "word/document.xml", "Word (.docx)")
    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not read .docx document: {exc}") from exc

    table_grids: list[tuple[str, list[list[str]]]] = []
    total_rows = 0
    for t_idx, table in enumerate(doc.tables, start=1):
        grid: list[list[str]] = []
        for row in table.rows:
            total_rows += 1
            if total_rows > MAX_MAILS_ROWS:
                raise ValueError(f"File exceeds maximum limit of {MAX_MAILS_ROWS:,} rows.")
            grid.append([_clean_cell_str(cell.text) for cell in row.cells])
        if grid:
            table_grids.append((f"Table {t_idx}", grid))

    para_lines: list[str] = []
    for para in doc.paragraphs:
        for line in para.text.splitlines():
            total_rows += 1
            if total_rows > MAX_MAILS_ROWS:
                raise ValueError(f"File exceeds maximum limit of {MAX_MAILS_ROWS:,} rows.")
            if line.strip():
                para_lines.append(line.strip())

    return table_grids, para_lines


def _extract_pdf_lines(data: bytes) -> list[str]:
    if not data.lstrip().startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file: file signature does not start with %PDF-.")
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Corrupted or unreadable PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs cannot be parsed; upload an unencrypted PDF.")

    lines: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        for line in txt.splitlines():
            if line.strip():
                lines.append(line.strip())

    if not lines:
        raise ValueError("This PDF has no readable text; upload a text-based file.")
    return lines


def _extract_json_content(
    data: bytes,
) -> tuple[list[tuple[str, list[list[str]]]], list[str]]:
    _check_text_not_binary(data)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("JSON file must be valid UTF-8 text.") from exc
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON syntax: {exc}") from exc

    # Unwrap wrapper dicts such as {"recipients": [...]} or {"students": [...]}
    if isinstance(parsed, dict):
        list_vals = [v for v in parsed.values() if isinstance(v, list)]
        if len(list_vals) == 1:
            parsed = list_vals[0]
        else:
            # Map department/year keys -> lists of emails or dicts
            lines: list[str] = []
            for k, v in parsed.items():
                if isinstance(v, list):
                    lines.append(str(k))
                    for item in v:
                        if isinstance(item, dict):
                            lines.append(", ".join(f"{dk}: {dv}" for dk, dv in item.items()))
                        else:
                            lines.append(str(item))
                else:
                    lines.append(f"{k}: {v}")
            return [], lines

    if not isinstance(parsed, list):
        raise ValueError("JSON file must contain a list of records or email strings.")
    if len(parsed) > MAX_MAILS_ROWS:
        raise ValueError(f"File exceeds maximum limit of {MAX_MAILS_ROWS:,} rows.")

    if all(isinstance(item, dict) for item in parsed) and parsed:
        keys: list[str] = []
        for item in parsed:
            for k in item.keys():
                ks = str(k).strip()
                if ks and ks not in keys:
                    keys.append(ks)
        grid: list[list[str]] = [keys]
        for item in parsed:
            grid.append([_clean_cell_str(item.get(k, "")) for k in keys])
        return [("JSON", grid)], []

    if all(isinstance(item, list) for item in parsed) and parsed:
        grid = [[_clean_cell_str(c) for c in row] for row in parsed]
        return [("JSON", grid)], []

    lines = [_clean_cell_str(item) for item in parsed if _clean_cell_str(item)]
    return [], lines


def _detect_header_in_sheet(
    grid: list[list[str]],
    *,
    email_override: str | None = None,
) -> tuple[int, dict[str, int], list[str]]:
    """Find best header row in first 15 rows; auto-detect email column by cell content if needed."""
    scan_limit = min(HEADER_SCAN_ROWS, len(grid))
    best_row = -1
    best_score = 0
    best_map: dict[str, int] = {}
    best_headers: list[str] = []

    override_compact = _compact_key(email_override) if email_override else ""

    for r_idx in range(scan_limit):
        row = grid[r_idx]
        if not any(cell.strip() for cell in row):
            continue
        col_map: dict[str, int] = {}
        for c_idx, cell in enumerate(row):
            compact = _compact_key(cell)
            if not compact:
                continue
            if override_compact and (
                cell.strip().lower() == str(email_override).strip().lower()
                or compact == override_compact
            ):
                col_map.setdefault("email", c_idx)
            elif compact in _EMAIL_HEADERS:
                col_map.setdefault("email", c_idx)
            elif compact in _DEPT_HEADERS:
                col_map.setdefault("department", c_idx)
            elif compact in _YEAR_HEADERS:
                col_map.setdefault("year", c_idx)
            elif compact in _NAME_HEADERS:
                col_map.setdefault("name", c_idx)

        score = len(col_map)
        if "email" in col_map:
            score += 2
        if score > best_score:
            best_score = score
            best_row = r_idx
            best_map = col_map
            best_headers = [cell.strip() or f"Column {c_idx + 1}" for c_idx, cell in enumerate(row)]

    if best_row == -1:
        for r_idx in range(scan_limit):
            row = grid[r_idx]
            if any(cell.strip() for cell in row):
                best_row = r_idx
                best_headers = [
                    cell.strip() or f"Column {c_idx + 1}" for c_idx, cell in enumerate(row)
                ]
                best_map = {}
                break
        if best_row == -1:
            return 0, {}, []

    if override_compact and "email" not in best_map:
        for c_idx, cell in enumerate(best_headers):
            if (
                cell.strip().lower() == str(email_override).strip().lower()
                or _compact_key(cell) == override_compact
            ):
                best_map["email"] = c_idx
                break

    # Content-based email auto-detection when header name wasn't standard
    if "email" not in best_map and best_headers:
        col_counts: dict[int, int] = {}
        for row in grid[best_row + 1 : best_row + 100]:
            for c_idx, cell in enumerate(row):
                if "@" in cell and is_valid_email_cell(normalize_email_cell(cell)):
                    col_counts[c_idx] = col_counts.get(c_idx, 0) + 1
        if col_counts:
            best_col = max(col_counts, key=lambda idx: col_counts[idx])
            best_map["email"] = best_col
        elif any(
            "@" in cell and is_valid_email_cell(normalize_email_cell(cell))
            for cell in grid[best_row]
        ):
            # Headerless single/multi column data starting right on row 0
            for c_idx, cell in enumerate(grid[best_row]):
                if "@" in cell and is_valid_email_cell(normalize_email_cell(cell)):
                    best_map["email"] = c_idx
                    best_row = max(-1, best_row - 1)
                    break

    return best_row, best_map, best_headers


def _detect_dept_and_year_in_phrase(
    text: str,
    aliases: dict[str, str],
) -> tuple[str | None, str | None]:
    """Identify a normalized department and/or year from a non-email heading or fragment."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return None, None

    found_dept: str | None = None
    found_year: str | None = None

    # Strip label prefixes like "Department:" or "Year:"
    dept_label_match = re.match(
        r"^(?:department|dept|branch|course|stream)\s*[:\-]\s*(.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if dept_label_match:
        cand = dept_label_match.group(1).strip()
        if cand:
            found_dept = normalize_department(cand, aliases=aliases)

    year_label_match = re.match(
        r"^(?:year|yr|batch|class)\s*[:\-]\s*(.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if year_label_match:
        cand = year_label_match.group(1).strip()
        yr = normalize_year(cand)
        if yr != "Not specified":
            found_year = yr

    # Split mixed fragments like "IT, 3rd year" or "CSE - 2nd"
    chunks = [c.strip() for c in re.split(r"[,;|/()]+|\s+-\s+", cleaned) if c.strip()]
    for chunk in chunks:
        c_compact = _compact_key(chunk)
        if found_dept is None and c_compact in aliases:
            found_dept = aliases[c_compact]
        if found_year is None and (
            c_compact in _YEAR_ORDINALS
            or re.fullmatch(r"\d{4}", chunk)
            or re.fullmatch(r"batch\s*\d{4}", chunk, flags=re.IGNORECASE)
        ):
            yr = normalize_year(chunk)
            if yr != "Not specified":
                found_year = yr

    # Inline regex fallback inside multi-word heading lines like "3rd year CSE students"
    if found_year is None:
        m_yr = re.search(
            r"\b(?:(1st|first|i)|(2nd|second|ii)|(3rd|third|iii)|(4th|fourth|iv))\s+year\b|\bbatch\s*(\d{4})\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_yr:
            if m_yr.group(1):
                found_year = "1st year"
            elif m_yr.group(2):
                found_year = "2nd year"
            elif m_yr.group(3):
                found_year = "3rd year"
            elif m_yr.group(4):
                found_year = "4th year"
            elif m_yr.group(5):
                found_year = f"Batch {m_yr.group(5)}"

    if found_dept is None:
        lower_c = cleaned.lower()
        for alias_k, canonical in aliases.items():
            if len(alias_k) <= 2:
                if re.search(rf"(?<![a-z0-9]){re.escape(alias_k)}(?![a-z0-9])", lower_c):
                    found_dept = canonical
                    break
            else:
                if alias_k in _compact_key(cleaned):
                    found_dept = canonical
                    break

    return found_dept, found_year


def _parse_text_lines_to_parsed_file(
    lines: list[str],
    filename: str,
    aliases: dict[str, str],
) -> ParsedMailsFile:
    """Parse plain-text lines / headings into ParsedMailsFile with automatic fallback."""
    heading_dept: str | None = None
    heading_year: str | None = None

    raw_records: list[tuple[str, str | None, str | None]] = []
    seen_emails: set[str] = set()
    invalid_count = 0
    duplicate_count = 0
    any_dept_found = False
    any_year_found = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        extracted = _EMAIL_EXTRACT_RE.findall(stripped)
        if not extracted:
            # Check for malformed '@' tokens first
            at_tokens = _ANY_AT_TOKEN_RE.findall(stripped)
            valid_at = [normalize_email_cell(t) for t in at_tokens if is_valid_email_cell(normalize_email_cell(t))]
            if at_tokens and not valid_at:
                invalid_count += len(at_tokens)
                continue
            # Heading line: check for department / year context
            h_dept, h_year = _detect_dept_and_year_in_phrase(stripped, aliases)
            if h_dept is not None:
                heading_dept = h_dept
            if h_year is not None:
                heading_year = h_year
            continue

        remainder = _EMAIL_EXTRACT_RE.sub(" ", stripped)
        line_dept, line_year = _detect_dept_and_year_in_phrase(remainder, aliases)
        eff_dept = line_dept if line_dept is not None else heading_dept
        eff_year = line_year if line_year is not None else heading_year

        for tok in _ANY_AT_TOKEN_RE.findall(stripped):
            norm = normalize_email_cell(tok)
            if not is_valid_email_cell(norm):
                invalid_count += 1

        for raw_email in extracted:
            norm = normalize_email_cell(raw_email)
            if not is_valid_email_cell(norm):
                continue
            if norm in seen_emails:
                duplicate_count += 1
                continue
            seen_emails.add(norm)
            if eff_dept is not None:
                any_dept_found = True
            if eff_year is not None:
                any_year_found = True
            raw_records.append((norm, eff_dept, eff_year))

    if not raw_records:
        raise ValueError("No valid email addresses found in the uploaded file.")

    # If neither department nor year was found anywhere -> single "All emails in this file" option
    if not any_dept_found and not any_year_found:
        rows = [
            ParsedMailRow(
                email=email,
                department=_ALL_EMAILS_LABEL,
                year=_ALL_EMAILS_LABEL,
            )
            for email, _, _ in raw_records
        ]
        return ParsedMailsFile(
            filename=filename,
            rows=rows,
            departments=[_ALL_EMAILS_LABEL],
            years=[_ALL_EMAILS_LABEL],
            has_department=True,
            has_year=True,
            only_emails_mode=True,
            invalid_count=invalid_count,
            duplicate_count=duplicate_count,
        )

    rows = [
        ParsedMailRow(
            email=email,
            department=d or "Not specified",
            year=y or "Not specified",
        )
        for email, d, y in raw_records
    ]
    depts = (
        sorted({r.department for r in rows}, key=lambda x: (x == "Not specified", x.lower()))
        if any_dept_found
        else []
    )
    years = sorted({r.year for r in rows}, key=_sort_year_key) if any_year_found else []

    return ParsedMailsFile(
        filename=filename,
        rows=rows,
        departments=depts,
        years=years,
        has_department=any_dept_found,
        has_year=any_year_found,
        only_emails_mode=False,
        invalid_count=invalid_count,
        duplicate_count=duplicate_count,
    )


def _sort_year_key(label: str) -> tuple[int, str]:
    if label == "Not specified":
        return (9999, label)
    for prefix, order in (("1st", 1), ("2nd", 2), ("3rd", 3), ("4th", 4)):
        if label.startswith(prefix):
            return (order, label)
    if label.startswith("Batch "):
        return (100, label)
    return (500, label)


def _parse_table_grids_to_parsed_file(
    raw_sheets: list[tuple[str, list[list[str]]]],
    filename: str,
    aliases: dict[str, str],
    *,
    email_column: str | None = None,
) -> ParsedMailsFile:
    sheet_inspections: list[tuple[str, list[list[str]], int, dict[str, int], list[str]]] = []
    any_email_col = False
    any_dept_col = False
    any_year_col = False
    sheets_with_emails = 0
    candidate_columns: list[str] = []

    for sheet_name, grid in raw_sheets:
        if not any(any(c.strip() for c in r) for r in grid):
            continue
        hdr_idx, col_map, headers = _detect_header_in_sheet(
            grid, email_override=email_column
        )
        for h in headers:
            if h and h not in candidate_columns:
                candidate_columns.append(h)
        if "email" in col_map:
            any_email_col = True
            e_idx = col_map["email"]
            start_r = max(0, hdr_idx + 1)
            if any(e_idx < len(r) and "@" in r[e_idx] for r in grid[start_r:]):
                sheets_with_emails += 1
        if "department" in col_map:
            any_dept_col = True
        if "year" in col_map:
            any_year_col = True
        sheet_inspections.append((sheet_name, grid, hdr_idx, col_map, headers))

    if not any_email_col:
        return ParsedMailsFile(
            filename=filename,
            needs_email_mapping=bool(candidate_columns),
            auto_detect_reason=(
                "Could not detect an email column automatically. Select the email column below."
                if candidate_columns
                else "No readable columns found in the uploaded file."
            ),
            available_columns=candidate_columns,
            sheet_names=[s[0] for s in sheet_inspections],
        )

    use_sheet_as_dept = (not any_dept_col) and (sheets_with_emails >= 2)
    effective_has_dept = any_dept_col or use_sheet_as_dept

    rows: list[ParsedMailRow] = []
    seen_emails: set[str] = set()
    invalid_count = 0
    duplicate_count = 0
    dept_order: dict[str, None] = {}
    year_order: dict[str, None] = {}

    for sheet_name, grid, hdr_idx, col_map, _headers in sheet_inspections:
        if "email" not in col_map:
            continue
        e_idx = col_map["email"]
        d_idx = col_map.get("department")
        y_idx = col_map.get("year")
        n_idx = col_map.get("name")

        start_r = max(0, hdr_idx + 1)
        for raw_row in grid[start_r:]:
            if not any(cell.strip() for cell in raw_row):
                continue
            raw_email_cell = raw_row[e_idx] if e_idx < len(raw_row) else ""
            if not raw_email_cell:
                continue
            norm_email = normalize_email_cell(raw_email_cell)
            if not is_valid_email_cell(norm_email):
                invalid_count += 1
                continue
            if norm_email in seen_emails:
                duplicate_count += 1
                continue
            seen_emails.add(norm_email)

            if d_idx is not None:
                raw_dept = raw_row[d_idx] if d_idx < len(raw_row) else ""
                dept_val = normalize_department(raw_dept, aliases=aliases)
            elif use_sheet_as_dept:
                dept_val = normalize_department(sheet_name, aliases=aliases)
            else:
                dept_val = "Not specified"

            if y_idx is not None:
                raw_year = raw_row[y_idx] if y_idx < len(raw_row) else ""
                year_val = normalize_year(raw_year)
            else:
                year_val = "Not specified"

            name_val = (
                raw_row[n_idx] if n_idx is not None and n_idx < len(raw_row) else ""
            )

            rows.append(
                ParsedMailRow(
                    email=norm_email,
                    department=dept_val,
                    year=year_val,
                    name=name_val,
                )
            )
            if effective_has_dept:
                dept_order.setdefault(dept_val, None)
            if any_year_col:
                year_order.setdefault(year_val, None)

    if not rows:
        raise ValueError("No valid email addresses found in the uploaded file.")

    only_emails_mode = (not effective_has_dept) and (not any_year_col)
    if only_emails_mode:
        rows = [
            ParsedMailRow(
                email=r.email,
                department=_ALL_EMAILS_LABEL,
                year=_ALL_EMAILS_LABEL,
                name=r.name,
            )
            for r in rows
        ]
        return ParsedMailsFile(
            filename=filename,
            rows=rows,
            departments=[_ALL_EMAILS_LABEL],
            years=[_ALL_EMAILS_LABEL],
            has_department=True,
            has_year=True,
            only_emails_mode=True,
            invalid_count=invalid_count,
            duplicate_count=duplicate_count,
            available_columns=candidate_columns,
            sheet_names=[s[0] for s in sheet_inspections],
        )

    sorted_depts = sorted(dept_order.keys(), key=lambda x: (x == "Not specified", x.lower()))
    sorted_years = sorted(year_order.keys(), key=_sort_year_key)

    return ParsedMailsFile(
        filename=filename,
        rows=rows,
        departments=sorted_depts,
        years=sorted_years,
        has_department=effective_has_dept,
        has_year=any_year_col,
        only_emails_mode=False,
        invalid_count=invalid_count,
        duplicate_count=duplicate_count,
        needs_email_mapping=False,
        available_columns=candidate_columns,
        sheet_names=[s[0] for s in sheet_inspections],
    )


def parse_mails_upload(
    data: bytes,
    filename: str,
    *,
    email_column: str | None = None,
    dept_aliases: dict[str, str] | None = None,
) -> ParsedMailsFile:
    """Parse any supported mail list file in memory (.xlsx/.xls/.csv/.tsv/.txt/.json/.docx/.pdf)."""
    if not data:
        raise ValueError("The uploaded file is empty.")
    if len(data) > MAX_MAILS_FILE_BYTES:
        raise ValueError("File exceeds the 10 MB per-file limit.")

    lower = (filename or "").strip().lower()
    aliases = dept_aliases or load_department_aliases()

    if lower.endswith((".xlsx", ".xlsm")):
        grids = _extract_xlsx_grids(data)
        return _parse_table_grids_to_parsed_file(grids, filename, aliases, email_column=email_column)

    if lower.endswith(".xls"):
        grids = _extract_xls_grids(data)
        return _parse_table_grids_to_parsed_file(grids, filename, aliases, email_column=email_column)

    if lower.endswith(".csv"):
        grids = _extract_delimited_grid(data, ",")
        return _parse_table_grids_to_parsed_file(grids, filename, aliases, email_column=email_column)

    if lower.endswith(".tsv"):
        grids = _extract_delimited_grid(data, "\t")
        return _parse_table_grids_to_parsed_file(grids, filename, aliases, email_column=email_column)

    if lower.endswith(".txt"):
        _check_text_not_binary(data)
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
        lines = text.splitlines()[:MAX_MAILS_ROWS]
        return _parse_text_lines_to_parsed_file(lines, filename, aliases)

    if lower.endswith(".pdf"):
        lines = _extract_pdf_lines(data)[:MAX_MAILS_ROWS]
        return _parse_text_lines_to_parsed_file(lines, filename, aliases)

    if lower.endswith(".json"):
        grids, lines = _extract_json_content(data)
        if grids:
            return _parse_table_grids_to_parsed_file(grids, filename, aliases, email_column=email_column)
        return _parse_text_lines_to_parsed_file(lines, filename, aliases)

    if lower.endswith(".docx"):
        grids, para_lines = _extract_docx_content(data)
        if grids:
            return _parse_table_grids_to_parsed_file(grids, filename, aliases, email_column=email_column)
        return _parse_text_lines_to_parsed_file(para_lines, filename, aliases)

    raise ValueError(
        "Unsupported file type. Upload .xlsx, .xls, .csv, .tsv, .txt, .json, .docx, or .pdf."
    )


def resolve_checklist_selection(
    selected: list[str], available_options: list[str]
) -> list[str]:
    """Expand 'All' if chosen and preserve clean option list."""
    clean = [str(s).strip() for s in (selected or []) if str(s).strip()]
    if not clean:
        return []
    if "All" in clean:
        return list(available_options)
    valid_set = set(available_options)
    return [item for item in clean if item in valid_set]


def filter_recipients(
    parsed: ParsedMailsFile | None,
    selected_departments: list[str],
    selected_years: list[str],
) -> list[str]:
    """Filter recipients where department AND year match active checklist selections.

    An empty list does not filter on that dimension, and at least one list must
    contain a selection; otherwise returns [].
    """
    if parsed is None or not parsed.rows:
        return []

    if parsed.only_emails_mode:
        sel_all = (
            _ALL_EMAILS_LABEL in (selected_departments or [])
            or _ALL_EMAILS_LABEL in (selected_years or [])
            or "All" in (selected_departments or [])
            or "All" in (selected_years or [])
        )
        if not sel_all:
            return []
        out: list[str] = []
        seen: set[str] = set()
        for row in parsed.rows:
            if row.email not in seen and is_valid_email_cell(row.email):
                seen.add(row.email)
                out.append(row.email)
        return out

    eff_depts = (
        resolve_checklist_selection(selected_departments, parsed.departments)
        if parsed.has_department
        else []
    )
    eff_years = (
        resolve_checklist_selection(selected_years, parsed.years)
        if parsed.has_year
        else []
    )

    if not eff_depts and not eff_years:
        return []

    dept_set = set(eff_depts)
    year_set = set(eff_years)

    result: list[str] = []
    seen = set()
    for row in parsed.rows:
        if dept_set and row.department not in dept_set:
            continue
        if year_set and row.year not in year_set:
            continue
        if row.email not in seen and is_valid_email_cell(row.email):
            seen.add(row.email)
            result.append(row.email)
    return result


def extract_dept_year_mentions(
    text: str,
    available_depts: list[str],
    available_years: list[str],
) -> tuple[list[str], list[str]]:
    """Extract normalized departments and years explicitly named in a user prompt."""
    if not text or not text.strip():
        return [], []
    aliases = load_department_aliases()
    lower_text = text.lower()
    matched_depts: list[str] = []
    matched_years: list[str] = []

    dept_candidates = set(available_depts) | set(DEFAULT_DEPT_ALIASES.values())
    for alias_k, canonical in aliases.items():
        if canonical not in dept_candidates and available_depts:
            continue
        if len(alias_k) <= 2:
            pattern = rf"(?<![a-z0-9]){re.escape(alias_k)}(?![a-z0-9])"
            if re.search(pattern, lower_text):
                if (not available_depts or canonical in available_depts) and canonical not in matched_depts:
                    matched_depts.append(canonical)
        else:
            canon_pat = rf"(?<![a-z0-9]){re.escape(canonical.lower())}(?![a-z0-9])"
            if re.search(canon_pat, lower_text) or alias_k in _compact_key(text):
                if (not available_depts or canonical in available_depts) and canonical not in matched_depts:
                    matched_depts.append(canonical)

    for dept in available_depts:
        if dept not in matched_depts:
            pat = rf"(?<![a-z0-9]){re.escape(dept.lower())}(?![a-z0-9])"
            if re.search(pat, lower_text):
                matched_depts.append(dept)

    year_patterns = [
        ("1st year", r"\b(?:1st|first)\s+year\b"),
        ("2nd year", r"\b(?:2nd|second)\s+year\b"),
        ("3rd year", r"\b(?:3rd|third)\s+year\b"),
        ("4th year", r"\b(?:4th|fourth)\s+year\b"),
    ]
    for canon_yr, pat in year_patterns:
        if re.search(pat, lower_text):
            if (not available_years or canon_yr in available_years) and canon_yr not in matched_years:
                matched_years.append(canon_yr)

    for yr in available_years:
        if yr not in matched_years and yr.lower() in lower_text:
            matched_years.append(yr)

    return matched_depts, matched_years


def format_addressee_from_selection(
    selected_departments: list[str],
    selected_years: list[str],
    available_departments: list[str] | None = None,
    available_years: list[str] | None = None,
) -> str:
    """Format a formal university 'To' addressee line strictly from selected depts/years."""
    avail_d = available_departments or []
    avail_y = available_years or []

    depts = (
        resolve_checklist_selection(selected_departments, avail_d)
        if avail_d
        else [d for d in selected_departments if d and d != "All"]
    )
    years = (
        resolve_checklist_selection(selected_years, avail_y)
        if avail_y
        else [y for y in selected_years if y and y != "All"]
    )

    if _ALL_EMAILS_LABEL in depts or _ALL_EMAILS_LABEL in years:
        return "All the Students"

    all_depts_selected = bool(avail_d) and set(depts) == set(avail_d)
    all_years_selected = bool(avail_y) and set(years) == set(avail_y)

    real_years = [y for y in years if y != "Not specified"]
    real_depts = [d for d in depts if d != "Not specified"]

    year_phrase = ""
    if real_years and not all_years_selected:
        if len(real_years) == 1:
            year_phrase = f"{real_years[0]} "
        elif len(real_years) == 2:
            year_phrase = f"{real_years[0]} and {real_years[1]} "
        else:
            year_phrase = ", ".join(real_years[:-1]) + f" and {real_years[-1]} "

    if not real_depts or all_depts_selected:
        if year_phrase:
            return f"All the {year_phrase}students"
        return "All the Students"

    if len(real_depts) == 1:
        dept_phrase = f"the Department of {real_depts[0]}"
    elif len(real_depts) == 2:
        dept_phrase = f"the Departments of {real_depts[0]} and {real_depts[1]}"
    else:
        dept_phrase = (
            "the Departments of "
            + ", ".join(real_depts[:-1])
            + f" and {real_depts[-1]}"
        )

    return f"All the {year_phrase}students of {dept_phrase}"


@dataclass(frozen=True)
class UploadedPdfInfo:
    """Validated uploaded PDF metadata and page-1 preview PNG bytes."""

    filename: str
    pdf_bytes: bytes
    sha256: str
    page_count: int
    default_subject: str
    page1_preview_png: bytes


def validate_uploaded_pdf(pdf_bytes: bytes, filename: str) -> UploadedPdfInfo:
    """Validate an uploaded PDF signature, size, encryption, page count, and page 1 preview."""
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the 10 MB size limit.")
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise ValueError(
            "Invalid PDF file: file signature does not start with %PDF-."
        )

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Corrupted or unreadable PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(
            "Encrypted or password-protected PDFs cannot be sent. Please upload an unencrypted PDF."
        )

    try:
        page_count = len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not read PDF pages: {exc}") from exc

    if page_count <= 0:
        raise ValueError("Uploaded PDF contains no pages.")
    if page_count > MAX_PDF_PAGES:
        raise ValueError(
            f"PDF has {page_count} pages, exceeding the {MAX_PDF_PAGES}-page limit."
        )

    try:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            page = doc[0]
            try:
                bitmap = page.render(scale=1.5)
                pil_img = bitmap.to_pil()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                preview_png = buf.getvalue()
            finally:
                page.close()
        finally:
            doc.close()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not render PDF preview (file may be corrupted): {exc}") from exc

    stem = Path(filename or "circular.pdf").stem
    default_subject = re.sub(r"[_-]+", " ", stem).strip() or "Circular"
    sha256 = hashlib.sha256(pdf_bytes).hexdigest()

    return UploadedPdfInfo(
        filename=Path(filename or "circular.pdf").name,
        pdf_bytes=pdf_bytes,
        sha256=sha256,
        page_count=page_count,
        default_subject=default_subject,
        page1_preview_png=preview_png,
    )
