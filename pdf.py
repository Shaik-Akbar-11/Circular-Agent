"""PDF generation for college circulars using fpdf2."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos

_UNICODE_REPLACEMENTS = {
    "\u2014": "--",  # em dash
    "\u2013": "-",   # en dash
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
    "\u2022": "*",   # bullet
    "\u2026": "...", # ellipsis
    "\u00a0": " ",   # non-breaking space
    "\u2212": "-",   # minus sign
    "\u200b": "",    # zero-width space
}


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


class _CircularPDF(FPDF):
    """A4 PDF document with page-number footer."""

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", size=9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 10, f"Page {self.page_no()} of {{nb}}", align="C")


def render_circular_pdf_bytes(
    subject: str,
    body: str,
    date_str: str | None = None,
) -> bytes:
    """Render a formal A4 circular PDF and return raw bytes."""
    clean_subject = sanitize_latin1(subject.strip()) or "Untitled Circular"
    clean_body = sanitize_latin1(body.strip())
    display_date = sanitize_latin1(
        date_str or datetime.now().strftime("%B %d, %Y")
    )

    pdf = _CircularPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(left=18, top=18, right=18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Heading
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(pdf.epw, 10, "CIRCULAR", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

    # Divider line
    y_pos = pdf.get_y() + 1
    pdf.set_draw_color(60, 60, 60)
    pdf.line(18, y_pos, 192, y_pos)
    pdf.ln(5)

    # Date line
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(pdf.epw, 6, f"Date: {display_date}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="R")
    pdf.ln(3)

    # Bold Subject
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(
        pdf.epw,
        7,
        f"Subject: {clean_subject}",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        wrapmode="CHAR",
    )
    pdf.ln(4)

    # Body paragraphs
    pdf.set_font("Helvetica", size=11)
    pdf.set_text_color(30, 30, 30)
    for line in clean_body.split("\n"):
        if not line.strip():
            pdf.ln(4)
        else:
            pdf.multi_cell(
                pdf.epw,
                6,
                line,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
                wrapmode="CHAR",
            )

    output = pdf.output()
    return bytes(output)


def generate_circular_pdf(
    subject: str,
    body: str,
    output_dir: Path | str = "circulars",
    date_str: str | None = None,
) -> Path:
    """Build and save a timestamped A4 circular PDF under output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = sanitize_filename(subject)
    candidate = out_dir / f"{timestamp}_{slug}.pdf"
    counter = 1
    while candidate.exists():
        candidate = out_dir / f"{timestamp}_{slug}_{counter}.pdf"
        counter += 1

    pdf_bytes = render_circular_pdf_bytes(subject=subject, body=body, date_str=date_str)
    candidate.write_bytes(pdf_bytes)
    return candidate
