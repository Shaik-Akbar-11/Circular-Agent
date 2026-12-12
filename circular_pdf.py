"""Official Aditya University circular PDF generator and preview rasterizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import io
import json
import logging
from pathlib import Path
import re
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image
import pypdfium2 as pdfium

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
DEFAULTS_PATH = BASE_DIR / "circular_defaults.json"

DEFAULT_SIGNATORY = "REGISTRAR"
DEFAULT_COPY_TO = [
    "The Vice-Chancellor for kind information.",
    "The Pro-Vice-Chancellor.",
    "All the Deans and Directors.",
    "All the Heads of Departments.",
    "The Finance Officer.",
    "The Controller of Examinations.",
    "The Administrative Officer.",
    "Guard File.",
]

_UNICODE_REPLACEMENTS = {
    "\u2014": "--",   # em dash
    "\u2013": "-",    # en dash
    "\u2018": "'",    # left single quote
    "\u2019": "'",    # right single quote
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u2022": "*",    # bullet
    "\u2026": "...",  # ellipsis
    "\u00a0": " ",    # non-breaking space
    "\u2212": "-",    # minus sign
    "\u200b": "",     # zero-width space
    "\u20b9": "Rs.",  # Indian rupee sign (Latin-1 fallback only)
}


def load_circular_defaults(
    defaults_path: Path | str | None = None,
) -> tuple[str, list[str]]:
    """Load default signatory and Copy to list from circular_defaults.json."""
    target = Path(defaults_path) if defaults_path is not None else DEFAULTS_PATH
    if not target.is_file():
        return DEFAULT_SIGNATORY, list(DEFAULT_COPY_TO)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return DEFAULT_SIGNATORY, list(DEFAULT_COPY_TO)
        signatory = str(raw.get("signatory", DEFAULT_SIGNATORY) or "").strip() or DEFAULT_SIGNATORY
        raw_copy = raw.get("copy_to", DEFAULT_COPY_TO)
        copy_to = (
            [str(item).strip() for item in raw_copy if str(item).strip()]
            if isinstance(raw_copy, list)
            else list(DEFAULT_COPY_TO)
        )
        return signatory, copy_to
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load %s (%s); using built-in defaults.", target, exc)
        return DEFAULT_SIGNATORY, list(DEFAULT_COPY_TO)


def check_pdf_assets(assets_dir: Path | str | None = None) -> list[str]:
    """Return descriptive messages for any missing logo or bundled font files."""
    resolved = Path(assets_dir) if assets_dir is not None else ASSETS_DIR
    missing: list[str] = []
    logo_path = resolved / "logo.png"
    if not logo_path.is_file():
        missing.append(f"Logo missing at {logo_path}")
    fonts_dir = resolved / "fonts"
    for fname in (
        "Tinos-Regular.ttf",
        "Tinos-Bold.ttf",
        "Tinos-Italic.ttf",
        "Tinos-BoldItalic.ttf",
        "Arimo-Regular.ttf",
        "Arimo-Bold.ttf",
    ):
        if not (fonts_dir / fname).is_file():
            missing.append(f"Font missing at {fonts_dir / fname}")
    return missing


def normalize_encl(raw: str | None) -> str:
    """Return '' when enclosure text is empty or a placeholder like 'None', 'N/A', '-'."""
    text = " ".join(str(raw or "").replace("\r\n", "\n").split()).strip()
    if text.lower() in {
        "",
        "none",
        "n/a",
        "na",
        "nil",
        "-",
        "--",
        "null",
        "no",
        "no enclosure",
        "no enclosures",
    }:
        return ""
    return text


def sanitize_latin1(text: str) -> str:
    """Normalize line endings and sanitize text so built-in Latin-1 PDF fonts never fail."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    for src, dst in _UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def sanitize_filename(name: str, max_len: int = 50) -> str:
    """Return a filesystem-safe ASCII slug for PDF filenames."""
    ascii_name = name.encode("ascii", errors="ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name).strip("_")
    if not slug:
        slug = "circular"
    return slug[:max_len].strip("_") or "circular"


def to_roman(num: int) -> str:
    """Convert a positive integer to a lowercase Roman numeral (1 -> 'i', 8 -> 'viii')."""
    if num <= 0:
        raise ValueError("Roman numerals require a positive integer.")
    pairs = (
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    )
    remaining = int(num)
    out: list[str] = []
    for value, numeral in pairs:
        while remaining >= value:
            out.append(numeral)
            remaining -= value
    return "".join(out)


@dataclass
class CircularData:
    """Structured circular content for the fixed Aditya University PDF template."""

    subject: str = ""
    paragraphs: list[str] = field(default_factory=list)
    ref_no: str = ""
    issue_date: str = ""
    signatory: str = ""
    addressee: str = ""
    encl: str = ""
    copy_to: list[str] = field(default_factory=list)

    def normalized(self) -> "CircularData":
        """Return a stripped copy with normalized non-empty paragraphs and copy_to lines."""
        clean_paragraphs = [
            " ".join(str(p).replace("\r\n", "\n").split())
            for p in (self.paragraphs or [])
            if str(p).strip()
        ]
        clean_copy_to = [
            " ".join(str(c).replace("\r\n", "\n").split())
            for c in (self.copy_to or [])
            if str(c).strip()
        ]
        return CircularData(
            subject=str(self.subject or "").strip(),
            paragraphs=clean_paragraphs,
            ref_no=str(self.ref_no or "").strip(),
            issue_date=str(self.issue_date or "").strip(),
            signatory=str(self.signatory or "").strip(),
            addressee=str(self.addressee or "").strip(),
            encl=normalize_encl(self.encl),
            copy_to=clean_copy_to,
        )

    def as_plain_body(self) -> str:
        """Join body paragraphs for editor text areas and fallback displays."""
        return "\n\n".join(self.normalized().paragraphs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize all fields into a deterministic JSON-safe dictionary."""
        return {
            "subject": str(self.subject or ""),
            "paragraphs": [str(p) for p in (self.paragraphs or [])],
            "ref_no": str(self.ref_no or ""),
            "issue_date": str(self.issue_date or ""),
            "signatory": str(self.signatory or ""),
            "addressee": str(self.addressee or ""),
            "encl": str(self.encl or ""),
            "copy_to": [str(c) for c in (self.copy_to or [])],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        *,
        fallback_subject: str = "",
        fallback_body: str = "",
    ) -> "CircularData":
        """Construct CircularData from a saved dict or legacy subject/body strings."""
        default_sig, default_copy = load_circular_defaults()
        if not data:
            paragraphs = (
                [p.strip() for p in re.split(r"\n\s*\n", fallback_body.strip()) if p.strip()]
                if fallback_body.strip()
                else []
            )
            return cls(
                subject=fallback_subject.strip(),
                paragraphs=paragraphs,
                signatory=default_sig,
                copy_to=default_copy,
            )

        raw_paragraphs = data.get("paragraphs")
        if isinstance(raw_paragraphs, list):
            paragraphs = [str(p) for p in raw_paragraphs if str(p).strip()]
        else:
            raw_text = str(data.get("body", "") or fallback_body).strip()
            paragraphs = (
                [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
                if raw_text
                else []
            )

        if "copy_to" in data and isinstance(data.get("copy_to"), list):
            copy_to = [str(c) for c in data["copy_to"] if str(c).strip()]
        else:
            copy_to = default_copy

        signatory = (
            str(data["signatory"]).strip()
            if "signatory" in data
            else default_sig
        )
        return cls(
            subject=str(data.get("subject", fallback_subject) or "").strip(),
            paragraphs=paragraphs,
            ref_no=str(data.get("ref_no", "") or "").strip(),
            issue_date=str(data.get("issue_date", "") or "").strip(),
            signatory=signatory,
            addressee=str(data.get("addressee", "") or "").strip(),
            encl=str(data.get("encl", "") or "").strip(),
            copy_to=copy_to,
        )


def compose_circular_email_body(data: CircularData) -> str:
    """Build the plain-text email body containing paragraphs and signatory."""
    clean = data.normalized()
    parts: list[str] = []
    if clean.paragraphs:
        parts.append("\n\n".join(clean.paragraphs))
    if clean.signatory:
        parts.append(clean.signatory.upper())
    return "\n\n".join(parts).strip()


class _OfficialCircularPDF(FPDF):
    """A4 portrait document styled after the official Aditya University circular."""

    def __init__(self, *, show_footer: bool = False, total_pages: int = 1) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.show_footer = show_footer
        self.total_pages = total_pages
        self.serif_family = "Times"
        self.sans_family = "Helvetica"
        self.latin1_fallback = False

    def footer(self) -> None:
        if not self.show_footer or self.total_pages <= 1:
            return
        self.set_y(-14)
        self.set_font(self.serif_family, size=10)
        self.set_text_color(0, 0, 0)
        self.cell(0, 8, f"Page {self.page_no()} of {self.total_pages}", align="C")


def _configure_fonts(pdf: _OfficialCircularPDF, assets_dir: Path) -> None:
    """Register bundled Tinos/Arimo TTF fonts, or fall back to core Times/Helvetica."""
    fonts_dir = assets_dir / "fonts"
    tinos_files = {
        "": fonts_dir / "Tinos-Regular.ttf",
        "B": fonts_dir / "Tinos-Bold.ttf",
        "I": fonts_dir / "Tinos-Italic.ttf",
        "BI": fonts_dir / "Tinos-BoldItalic.ttf",
    }
    arimo_files = {
        "": fonts_dir / "Arimo-Regular.ttf",
        "B": fonts_dir / "Arimo-Bold.ttf",
    }
    has_tinos = all(path.is_file() for path in tinos_files.values())
    has_arimo = all(path.is_file() for path in arimo_files.values())

    if has_tinos and has_arimo:
        for style, path in tinos_files.items():
            pdf.add_font("CircularSerif", style=style, fname=str(path))
        for style, path in arimo_files.items():
            pdf.add_font("CircularSans", style=style, fname=str(path))
        pdf.serif_family = "CircularSerif"
        pdf.sans_family = "CircularSans"
        pdf.latin1_fallback = False
    else:
        logger.error(
            "Bundled TTF fonts missing under %s; falling back to core Times/Helvetica.",
            fonts_dir,
        )
        pdf.serif_family = "Times"
        pdf.sans_family = "Helvetica"
        pdf.latin1_fallback = True


def _prep_text(pdf: _OfficialCircularPDF, text: str) -> str:
    """Return text prepared for the active font encoding."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    return sanitize_latin1(cleaned) if pdf.latin1_fallback else cleaned


def _render_letterhead(
    pdf: _OfficialCircularPDF,
    institution_name: str,
    assets_dir: Path,
    *,
    warn_missing_logo: bool,
) -> None:
    """Render page-1 centered institution logo + bold uppercase name + full-width rule."""
    title = _prep_text(pdf, (institution_name or "ADITYA UNIVERSITY").strip().upper())
    logo_path = assets_dir / "logo.png"

    pdf.set_font(pdf.sans_family, style="B", size=22)
    pdf.set_text_color(0, 0, 0)
    title_w = pdf.get_string_width(title)

    top_y = pdf.t_margin
    page_center_x = pdf.w / 2.0

    if logo_path.is_file():
        logo_h = 18.0
        try:
            with Image.open(logo_path) as img:
                w_px, h_px = img.size
                logo_w = logo_h * (w_px / h_px) if h_px > 0 else logo_h
        except Exception:  # noqa: BLE001
            logo_w = logo_h
        gap = 4.5
        total_w = logo_w + gap + title_w
        start_x = max(pdf.l_margin, page_center_x - total_w / 2.0)

        pdf.image(str(logo_path), x=start_x, y=top_y, w=logo_w, h=logo_h)
        pdf.set_xy(start_x + logo_w + gap, top_y + (logo_h - 10.0) / 2.0)
        pdf.cell(title_w + 2.0, 10.0, title, align="L")
        rule_y = top_y + logo_h + 3.0
    else:
        if warn_missing_logo:
            logger.error(
                "Institution logo not found at %s; rendering letterhead without logo.",
                logo_path,
            )
        pdf.set_xy(pdf.l_margin, top_y + 2.0)
        pdf.cell(
            pdf.epw,
            11.0,
            title,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="C",
        )
        rule_y = pdf.get_y() + 2.5

    pdf.set_draw_color(0, 0, 0)
    pdf.set_line_width(0.35)
    pdf.line(pdf.l_margin, rule_y, pdf.w - pdf.r_margin, rule_y)
    pdf.set_xy(pdf.l_margin, rule_y + 3.0)


def _render_justified_indented_paragraph(
    pdf: _OfficialCircularPDF,
    text: str,
    *,
    left_x: float,
    usable_w: float,
    line_h: float,
    indent: float = 12.0,
) -> None:
    """Render one paragraph in 12pt serif with 12mm first-line indent and justified lines."""
    prepared = _prep_text(pdf, text)
    words = prepared.split()
    if not words:
        return

    first_w = max(20.0, usable_w - indent)

    line1_count = 0
    for idx in range(1, len(words) + 1):
        candidate = " ".join(words[:idx])
        if pdf.get_string_width(candidate) <= first_w:
            line1_count = idx
        else:
            break
    if line1_count == 0:
        line1_count = 1

    line1_words = words[:line1_count]
    remaining_words = words[line1_count:]

    needed_h = line_h * (2 if remaining_words else 1)
    if pdf.will_page_break(needed_h):
        pdf.add_page()

    cur_y = pdf.get_y()
    if not remaining_words:
        pdf.set_xy(left_x + indent, cur_y)
        pdf.cell(
            first_w,
            line_h,
            " ".join(line1_words),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="L",
        )
        return

    if len(line1_words) == 1:
        pdf.set_xy(left_x + indent, cur_y)
        pdf.cell(first_w, line_h, line1_words[0], align="L")
    else:
        total_words_w = sum(pdf.get_string_width(w) for w in line1_words)
        extra_gap = max(
            pdf.get_string_width(" "),
            (first_w - total_words_w) / (len(line1_words) - 1),
        )
        cur_x = left_x + indent
        for word in line1_words:
            word_w = pdf.get_string_width(word)
            pdf.set_xy(cur_x, cur_y)
            pdf.cell(word_w, line_h, word, align="L")
            cur_x += word_w + extra_gap

    pdf.set_xy(left_x, cur_y + line_h)
    pdf.multi_cell(
        usable_w,
        line_h,
        " ".join(remaining_words),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        align="J",
    )


def _render_signatory_text(
    pdf: _OfficialCircularPDF,
    sig_text: str,
    *,
    right_x: float,
    top_y: float,
) -> None:
    """Right-align signatory inside a 70mm column, wrapping or shrinking so it never overflows."""
    max_w = 70.0
    box_x = right_x - max_w
    font_size = 12.0
    pdf.set_font(pdf.serif_family, style="B", size=font_size)

    if pdf.get_string_width(sig_text) <= max_w:
        pdf.set_xy(box_x, top_y)
        pdf.cell(
            max_w,
            6.5,
            sig_text,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="R",
        )
        return

    # Shrink slightly if needed so no single token overflows 70 mm
    while font_size > 8.5:
        words = sig_text.split()
        if words and max(pdf.get_string_width(w) for w in words) <= max_w - 1.0:
            break
        font_size -= 0.5
        pdf.set_font(pdf.serif_family, style="B", size=font_size)

    # Check if 1-line fits after shrink, else wrap cleanly across 2+ right-aligned lines
    if pdf.get_string_width(sig_text) <= max_w:
        pdf.set_xy(box_x, top_y)
        pdf.cell(
            max_w,
            6.0,
            sig_text,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="R",
        )
        return

    pdf.set_xy(box_x, top_y)
    pdf.multi_cell(
        max_w,
        5.5,
        sig_text,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        align="R",
        wrapmode="CHAR",
    )


def _render_closing_group(
    pdf: _OfficialCircularPDF,
    data: CircularData,
    assets_dir: Path,
    *,
    left_x: float,
    usable_w: float,
    demo_mark: bool = True,
) -> None:
    """Render signature block, Encl, To, and Copy-to list atomically."""
    right_x = left_x + usable_w
    pdf.set_text_color(0, 0, 0)

    if data.signatory:
        sig_space_h = 24.0
        max_sig_w = 70.0
        sig_box_x = right_x - max_sig_w
        sig_area_top = pdf.get_y() + 4.0

        stamp_path = assets_dir / "stamp.png"
        signature_path = assets_dir / "signature.png"
        has_stamp = stamp_path.is_file()
        has_signature = signature_path.is_file()

        if has_stamp:
            try:
                with Image.open(stamp_path) as img:
                    sw, sh = img.size
                    st_w = min(24.0, 20.0 * (sw / sh) if sh > 0 else 20.0)
                pdf.image(
                    str(stamp_path),
                    x=right_x - max_sig_w + 4.0,
                    y=sig_area_top + 2.0,
                    w=st_w,
                    h=20.0,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not embed stamp image %s: %s", stamp_path, exc)

        if has_signature:
            try:
                with Image.open(signature_path) as img:
                    sw, sh = img.size
                    sg_w = min(44.0, 16.0 * (sw / sh) if sh > 0 else 32.0)
                pdf.image(
                    str(signature_path),
                    x=right_x - sg_w,
                    y=sig_area_top + 4.0,
                    w=sg_w,
                    h=16.0,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not embed signature image %s: %s", signature_path, exc)

        if not has_stamp and not has_signature and demo_mark:
            box_w = 58.0
            box_h = 13.0
            box_x = right_x - box_w
            box_y = sig_area_top + 6.0
            pdf.set_draw_color(0, 0, 0)
            pdf.set_line_width(0.25)
            pdf.rect(box_x, box_y, box_w, box_h)
            pdf.set_font(pdf.sans_family, style="B", size=7.5)
            pdf.set_xy(box_x + 1.0, box_y + 2.5)
            pdf.multi_cell(
                box_w - 2.0,
                4.0,
                "DEMO COPY - NOT\nOFFICIALLY SIGNED",
                align="C",
            )

        sig_text = _prep_text(pdf, data.signatory.upper())
        _render_signatory_text(
            pdf,
            sig_text,
            right_x=right_x,
            top_y=sig_area_top + sig_space_h,
        )
        pdf.ln(3.5)

    pdf.set_font(pdf.serif_family, style="", size=12)

    if data.encl:
        encl_label = "Encl: "
        label_w = pdf.get_string_width(encl_label)
        cur_y = pdf.get_y()
        pdf.set_xy(left_x, cur_y)
        pdf.cell(label_w, 6.2, encl_label, align="L")
        pdf.set_left_margin(left_x + label_w)
        pdf.set_xy(left_x + label_w, cur_y)
        pdf.multi_cell(
            usable_w - label_w,
            6.2,
            _prep_text(pdf, data.encl),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="L",
        )
        pdf.set_left_margin(left_x)
        pdf.set_x(left_x)
        pdf.ln(3.5)

    if data.addressee:
        pdf.set_x(left_x)
        pdf.cell(usable_w, 6.0, "To", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="L")
        for line in data.addressee.splitlines():
            stripped = line.strip()
            if stripped:
                pdf.set_x(left_x)
                pdf.multi_cell(
                    usable_w,
                    6.0,
                    _prep_text(pdf, stripped),
                    new_x=XPos.LMARGIN,
                    new_y=YPos.NEXT,
                    align="L",
                )
        pdf.ln(3.5)

    if data.copy_to:
        pdf.set_x(left_x)
        pdf.cell(
            usable_w,
            6.0,
            "Copy to",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="L",
        )
        numeral_offset = 10.0
        numeral_col_w = 10.0
        text_x = left_x + numeral_offset + numeral_col_w
        text_w = usable_w - numeral_offset - numeral_col_w

        for idx, item in enumerate(data.copy_to, start=1):
            label = f"{to_roman(idx)}."
            cur_y = pdf.get_y()
            pdf.set_xy(left_x + numeral_offset, cur_y)
            pdf.cell(numeral_col_w, 6.0, label, align="L")
            pdf.set_left_margin(text_x)
            pdf.set_xy(text_x, cur_y)
            pdf.multi_cell(
                text_w,
                6.0,
                _prep_text(pdf, item),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
                align="L",
            )
            pdf.set_left_margin(left_x)
            pdf.set_x(left_x)


def _build_pdf_document(
    data: CircularData,
    *,
    institution_name: str,
    assets_dir: Path,
    demo_mark: bool,
    show_footer: bool,
    total_pages: int,
    warn_missing_logo: bool,
) -> _OfficialCircularPDF:
    """Populate one PDF pass using the fixed Aditya University template."""
    pdf = _OfficialCircularPDF(show_footer=show_footer, total_pages=total_pages)
    _configure_fonts(pdf, assets_dir)
    pdf.set_margins(left=25.0, top=15.0, right=25.0)
    pdf.set_auto_page_break(auto=True, margin=20.0)
    pdf.add_page()

    left_x = pdf.l_margin
    usable_w = pdf.epw

    # Page 1 centered letterhead + horizontal rule
    _render_letterhead(
        pdf,
        institution_name,
        assets_dir,
        warn_missing_logo=warn_missing_logo,
    )

    # Reference number (left, only when non-empty) & Date (right)
    clean = data.normalized()
    if clean.ref_no or clean.issue_date:
        pdf.set_font(pdf.serif_family, style="", size=12)
        pdf.set_text_color(0, 0, 0)
        row_y = pdf.get_y()
        if clean.ref_no:
            pdf.set_xy(left_x, row_y)
            pdf.cell(usable_w * 0.65, 6.5, _prep_text(pdf, f"No. {clean.ref_no}"), align="L")
        if clean.issue_date:
            date_text = _prep_text(pdf, f"Date: {clean.issue_date}")
            pdf.set_xy(left_x, row_y)
            pdf.cell(usable_w, 6.5, date_text, align="R")
        pdf.set_xy(left_x, row_y + 6.5)

    # Centered bold letter-spaced underlined "CIRCULAR"
    pdf.ln(7.5)
    pdf.set_font(pdf.serif_family, style="B", size=14)
    pdf.set_text_color(0, 0, 0)
    pdf.set_char_spacing(2.8)
    heading = "CIRCULAR"
    heading_w = pdf.get_string_width(heading)
    heading_x = left_x + (usable_w - heading_w) / 2.0
    heading_y = pdf.get_y()
    pdf.set_xy(left_x, heading_y)
    pdf.cell(usable_w, 7.0, heading, align="C")
    pdf.set_char_spacing(0.0)
    pdf.set_draw_color(0, 0, 0)
    pdf.set_line_width(0.35)
    pdf.line(heading_x, heading_y + 6.4, heading_x + heading_w - 2.8, heading_y + 6.4)
    pdf.set_xy(left_x, heading_y + 7.0)
    pdf.ln(7.5)

    # Body paragraphs (12pt serif, 12mm indent, ~1.6 line spacing, justified)
    pdf.set_font(pdf.serif_family, style="", size=12)
    pdf.set_text_color(0, 0, 0)
    line_h = 6.8
    for para in clean.paragraphs:
        _render_justified_indented_paragraph(
            pdf,
            para,
            left_x=left_x,
            usable_w=usable_w,
            line_h=line_h,
            indent=12.0,
        )
        pdf.ln(3.5)

    # Closing block kept together atomically
    has_closing = bool(clean.signatory or clean.encl or clean.addressee or clean.copy_to)
    if has_closing:
        start_page = pdf.page_no()
        with pdf.offset_rendering():
            _render_closing_group(
                pdf,
                clean,
                assets_dir,
                left_x=left_x,
                usable_w=usable_w,
                demo_mark=demo_mark,
            )
            spilled = pdf.page_no() > start_page
        if spilled:
            pdf.add_page()
        _render_closing_group(
            pdf,
            clean,
            assets_dir,
            left_x=left_x,
            usable_w=usable_w,
            demo_mark=demo_mark,
        )

    return pdf


def render_circular_pdf_bytes(
    data: CircularData | None = None,
    *,
    subject: str = "",
    body: str = "",
    date_str: str | None = None,
    institution_name: str = "ADITYA UNIVERSITY",
    assets_dir: Path | str | None = None,
    demo_mark: bool = True,
) -> bytes:
    """Render an official A4 portrait circular PDF from CircularData and return bytes."""
    resolved_assets = Path(assets_dir) if assets_dir is not None else ASSETS_DIR
    if data is None:
        effective_data = CircularData.from_dict(
            None,
            fallback_subject=subject,
            fallback_body=body,
        )
        if date_str:
            effective_data.issue_date = date_str.strip()
        elif not effective_data.issue_date:
            effective_data.issue_date = datetime.now().strftime("%d.%m.%Y")
    else:
        effective_data = data

    first_pass = _build_pdf_document(
        effective_data,
        institution_name=institution_name,
        assets_dir=resolved_assets,
        demo_mark=demo_mark,
        show_footer=False,
        total_pages=1,
        warn_missing_logo=True,
    )
    total_pages = first_pass.page_no()
    if total_pages <= 1:
        return bytes(first_pass.output())

    second_pass = _build_pdf_document(
        effective_data,
        institution_name=institution_name,
        assets_dir=resolved_assets,
        demo_mark=demo_mark,
        show_footer=True,
        total_pages=total_pages,
        warn_missing_logo=False,
    )
    return bytes(second_pass.output())


def generate_circular_pdf(
    data: CircularData | None = None,
    *,
    subject: str = "",
    body: str = "",
    output_dir: Path | str = "circulars",
    date_str: str | None = None,
    institution_name: str = "ADITYA UNIVERSITY",
    assets_dir: Path | str | None = None,
    demo_mark: bool = True,
) -> Path:
    """Build and save a timestamped A4 circular PDF under output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_subject = data.subject if data is not None else subject
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = sanitize_filename(effective_subject or "circular")
    candidate = out_dir / f"{timestamp}_{slug}.pdf"
    counter = 1
    while candidate.exists():
        candidate = out_dir / f"{timestamp}_{slug}_{counter}.pdf"
        counter += 1

    pdf_bytes = render_circular_pdf_bytes(
        data,
        subject=subject,
        body=body,
        date_str=date_str,
        institution_name=institution_name,
        assets_dir=assets_dir,
        demo_mark=demo_mark,
    )
    candidate.write_bytes(pdf_bytes)
    return candidate


def render_pdf_pages_as_images(pdf_bytes: bytes, scale: float = 2.0) -> list[bytes]:
    """Rasterize PDF bytes into a list of PNG images (one per page) for UI preview."""
    if not pdf_bytes:
        return []
    images: list[bytes] = []
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                images.append(buf.getvalue())
            finally:
                page.close()
    finally:
        doc.close()
    return images
