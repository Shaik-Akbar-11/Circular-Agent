"""Tests for official Aditya University circular_pdf module and defaults."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from PIL import Image
from pypdf import PdfReader
import pypdfium2 as pdfium
import pytest

from circular_pdf import (
    CircularData,
    check_pdf_assets,
    compose_circular_email_body,
    load_circular_defaults,
    render_circular_pdf_bytes,
    render_pdf_pages_as_images,
)
from db import (
    get_next_ref_serial,
    increment_ref_serial,
    init_db,
    peek_default_ref_no,
)


def _sample_aditya_circular() -> CircularData:
    default_sig, default_copy = load_circular_defaults()
    return CircularData(
        subject="Group Insurance Scheme Opt-In 2026",
        paragraphs=[
            (
                "All the staff members of Aditya University are hereby informed that "
                "the list of staff members who have opted for the Group Insurance coverage "
                "for the calendar year 2026 has been finalized."
            ),
            (
                "Heads of Departments are requested to verify the enclosed list and report "
                "any discrepancies to the Office of the Registrar on or before 14-12-2026."
            ),
            (
                "No requests for additions or modifications in nominee particulars shall "
                "be entertained after the cutoff date."
            ),
        ],
        ref_no="AUS/Registrar/GC/2026/154",
        issue_date="07.12.2026",
        signatory=default_sig,
        addressee="All the Staff members",
        encl="List of staff members opted for the year 2026.",
        copy_to=default_copy,
    )


def test_sample_aditya_circular_pdf_structure_and_extraction() -> None:
    data = _sample_aditya_circular()
    pdf_bytes = render_circular_pdf_bytes(data)

    assert pdf_bytes.startswith(b"%PDF-")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 1
    page_text = reader.pages[0].extract_text()

    assert "ADITYA UNIVERSITY" in page_text
    assert "No. AUS/Registrar/GC/2026/154" in page_text
    assert "Date: 07.12.2026" in page_text
    assert "CIRCULAR" in page_text
    assert "REGISTRAR" in page_text
    assert "Encl:" in page_text
    assert "List of staff members opted for the year 2026." in page_text
    assert "All the Staff members" in page_text
    assert "Copy to" in page_text
    for roman in ("i.", "ii.", "iii.", "iv.", "v.", "vi.", "vii.", "viii."):
        assert roman in page_text
    assert "Group Insurance Scheme Opt-In 2026" not in page_text
    assert "Page 1 of" not in page_text

    png_pages = render_pdf_pages_as_images(pdf_bytes)
    assert len(png_pages) == 1
    assert png_pages[0].startswith(b"\x89PNG")


def test_multipage_circular_has_page_x_of_y_and_first_page_letterhead_only() -> None:
    default_sig, default_copy = load_circular_defaults()
    long_paragraphs = [
        (
            f"Paragraph {idx}: All faculty and administrative personnel are notified to adhere "
            "strictly to the academic schedule, examination invigilation rosters, laboratory "
            "compliance audits, and department reporting deadlines issued for the semester. "
            "Department coordinators must verify attendance registers weekly and submit certified "
            "statements to the central administrative office."
        )
        for idx in range(1, 10)
    ]
    data = CircularData(
        subject="Comprehensive Academic Compliance",
        paragraphs=long_paragraphs,
        ref_no="AUS/Registrar/GC/2026/155",
        issue_date="07.12.2026",
        signatory=default_sig,
        addressee="All the Staff members",
        copy_to=default_copy,
    )

    pdf_bytes = render_circular_pdf_bytes(data)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 2

    page1_text = reader.pages[0].extract_text()
    page2_text = reader.pages[1].extract_text()
    assert "ADITYA UNIVERSITY" in page1_text
    assert "ADITYA UNIVERSITY" not in page2_text
    assert "Page 1 of 2" in page1_text
    assert "Page 2 of 2" in page2_text


def test_optional_blocks_omitted_when_empty() -> None:
    data = CircularData(
        subject="Minimal Circular",
        paragraphs=["Classes will resume at 9:00 AM tomorrow."],
        ref_no="",
        issue_date="11.12.2026",
        signatory="PRINCIPAL",
        addressee="All Students",
        encl="",
        copy_to=[],
    )
    pdf_bytes = render_circular_pdf_bytes(data)
    text = PdfReader(io.BytesIO(pdf_bytes)).pages[0].extract_text()

    assert "Date: 11.12.2026" in text
    assert "PRINCIPAL" in text
    assert "All Students" in text
    assert "No." not in text
    assert "Encl:" not in text
    assert "Copy to" not in text


def test_font_fallback_and_missing_logo_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    empty_assets = tmp_path / "empty_assets"
    empty_assets.mkdir()
    data = CircularData(
        subject="Fee Notice",
        paragraphs=["Workshop registration fee is ₹500 per participant."],
        ref_no="",
        issue_date="11.12.2026",
        signatory="REGISTRAR",
        addressee="All 3rd Year IT Students",
    )
    with caplog.at_level(logging.WARNING):
        pdf_bytes = render_circular_pdf_bytes(
            data,
            institution_name="ADITYA UNIVERSITY",
            assets_dir=empty_assets,
        )

    assert pdf_bytes.startswith(b"%PDF-")
    text = PdfReader(io.BytesIO(pdf_bytes)).pages[0].extract_text()
    assert "Rs.500" in text
    assert "not found" in caplog.text.lower() or "missing" in caplog.text.lower()
    assert check_pdf_assets(empty_assets)


def test_embedded_logo_image_and_seal_placement(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    # Copy bundled fonts or point to real fonts
    real_fonts = Path(__file__).resolve().parent.parent / "assets" / "fonts"
    fonts_dir = assets_dir / "fonts"
    fonts_dir.mkdir()
    for ttf in real_fonts.glob("*.ttf"):
        (fonts_dir / ttf.name).write_bytes(ttf.read_bytes())

    # Create a real circular-seal PNG logo
    logo_img = Image.new("RGBA", (120, 120), (255, 255, 255, 0))
    for x in range(10, 110):
        for y in range(10, 110):
            dist = ((x - 60) ** 2 + (y - 60) ** 2) ** 0.5
            if 40 <= dist <= 48 or dist <= 18:
                logo_img.putpixel((x, y), (0, 0, 0, 255))
    logo_img.save(assets_dir / "logo.png")

    assert check_pdf_assets(assets_dir) == []

    data = _sample_aditya_circular()
    pdf_bytes = render_circular_pdf_bytes(data, assets_dir=assets_dir)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages[0].images) >= 1


def test_long_signatory_stays_within_right_margin() -> None:
    data = CircularData(
        subject="Long Signatory Check",
        paragraphs=["All staff members are requested to attend the review meeting."],
        issue_date="12.12.2026",
        signatory="DEAN OF ACADEMIC RESEARCH, INNOVATION AND STUDENT AFFAIRS",
        addressee="All Staff members",
    )
    pdf_bytes = render_circular_pdf_bytes(data)
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        tp = doc[0].get_textpage()
        text = tp.get_text_range()
        max_x_pt = max(
            tp.get_charbox(i)[2] for i in range(len(text)) if not text[i].isspace()
        )
        right_margin_pt = (210.0 - 25.0) * 72.0 / 25.4
        assert max_x_pt <= right_margin_pt + 1.0
    finally:
        doc.close()


def test_encl_placeholder_values_omitted() -> None:
    for bogus in ("", "None", "none", "N/A", "-", "nil"):
        data = CircularData(
            subject="Holiday Notice",
            paragraphs=["The University will remain closed on 25-12-2026."],
            issue_date="12.12.2026",
            signatory="REGISTRAR",
            addressee="All Staff and Students",
            encl=bogus,
        )
        text = PdfReader(io.BytesIO(render_circular_pdf_bytes(data))).pages[0].extract_text()
        assert "Encl" not in text
        assert "No." not in text


def test_demo_mark_presence_and_suppression_with_signature_file(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    data = CircularData(
        subject="Demo Mark Test",
        paragraphs=["This circular checks unsigned demo mark behavior."],
        issue_date="12.12.2026",
        signatory="REGISTRAR",
        addressee="All Students",
    )
    # Without signature.png / stamp.png -> DEMO COPY box shown
    unsigned_pdf = render_circular_pdf_bytes(data, assets_dir=assets_dir, demo_mark=True)
    unsigned_text = PdfReader(io.BytesIO(unsigned_pdf)).pages[0].extract_text()
    assert "DEMO COPY" in unsigned_text
    assert "OFFICIALLY SIGNED" in unsigned_text

    # Add signature.png -> DEMO COPY disappears automatically and image is embedded
    sig_img = Image.new("RGBA", (180, 60), (255, 255, 255, 0))
    for x in range(10, 170):
        sig_img.putpixel((x, 30), (0, 0, 0, 255))
    sig_img.save(assets_dir / "signature.png")

    signed_pdf = render_circular_pdf_bytes(data, assets_dir=assets_dir, demo_mark=True)
    reader = PdfReader(io.BytesIO(signed_pdf))
    signed_text = reader.pages[0].extract_text()
    assert "DEMO COPY" not in signed_text
    assert len(reader.pages[0].images) >= 1


def test_email_body_contains_paragraphs_and_signatory() -> None:
    data = _sample_aditya_circular()
    body = compose_circular_email_body(data)
    assert "Calendar year 2026".lower() in body.lower()
    assert body.endswith("REGISTRAR")
    assert "Copy to" not in body


def test_circular_defaults_json_loads_signatory_and_copy_to() -> None:
    signatory, copy_to = load_circular_defaults()
    assert signatory == "REGISTRAR"
    assert len(copy_to) >= 1
    assert "Guard File." in copy_to


def test_ref_counter_increments_per_year_in_db(tmp_path: Path) -> None:
    db_path = tmp_path / "refs.db"
    init_db(db_path)

    assert get_next_ref_serial(db_path, 2026) == 1
    assert peek_default_ref_no(db_path, "AUS/Registrar/GC", year=2026) == "AUS/Registrar/GC/2026/1"
    assert get_next_ref_serial(db_path, 2026) == 1
    assert peek_default_ref_no(db_path, "", year=2026) == ""

    assert increment_ref_serial(db_path, 2026) == 1
    assert get_next_ref_serial(db_path, 2026) == 2
    assert peek_default_ref_no(db_path, "AUS/Registrar/GC", year=2026) == "AUS/Registrar/GC/2026/2"
    assert peek_default_ref_no(db_path, "AUS/Registrar/GC", year=2027) == "AUS/Registrar/GC/2027/1"
