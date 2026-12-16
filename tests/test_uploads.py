"""Tests for universal multi-format mail file parsing, security guards, and PDF validation."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile

from docx import Document as DocxDocument
from fpdf import FPDF
import openpyxl
from pypdf import PdfWriter
import pytest

from circular_pdf import CircularData, render_circular_pdf_bytes
from uploads import (
    MAX_MAILS_FILE_BYTES,
    MAX_PDF_PAGES,
    filter_recipients,
    format_addressee_from_selection,
    normalize_department,
    normalize_year,
    parse_mails_upload,
    validate_uploaded_pdf,
)


def _make_workbook_bytes(sheets: dict[str, list[list[object]]]) -> bytes:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(list(row))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_text_pdf_bytes(lines: list[str]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def _make_docx_table_bytes(rows: list[list[str]]) -> bytes:
    doc = DocxDocument()
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            table.cell(r_i, c_i).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_four_departments_mixed_year_formats_and_header_offset() -> None:
    xlsx = _make_workbook_bytes(
        {
            "Directory": [
                ["Aditya University Directory"],
                [],
                ["Full Name", "Dept", "Batch", "Mail ID"],
                ["Alice", "Information Technology", "1", "Alice@Edu.in"],
                ["Bob", "IT", "1st", "bob@edu.in"],
                ["Charlie", "Computer Science and Engineering", "I", "charlie@edu.in"],
                ["Dana", "CSE", "First", "dana@edu.in"],
                ["Eve", "ECE", "2nd", "eve@edu.in"],
                ["Frank", "EEE", "3", "frank@edu.in"],
                ["Grace", "IT", "2027", "grace@edu.in"],
                ["Hank", "IT", "", "hank@edu.in"],
                ["Dup", "IT", "1st year", "alice@edu.in"],
                ["Bad", "IT", "1st year", "not-an-email"],
            ]
        }
    )

    parsed = parse_mails_upload(xlsx, "students.xlsx")
    assert parsed.needs_email_mapping is False
    assert parsed.has_department is True
    assert parsed.has_year is True
    assert parsed.departments == ["CSE", "ECE", "EEE", "IT"]
    assert parsed.years == ["1st year", "2nd year", "3rd year", "Batch 2027", "Not specified"]
    assert parsed.duplicate_count == 1
    assert parsed.invalid_count == 1

    assert filter_recipients(parsed, ["IT"], ["1st year"]) == ["alice@edu.in", "bob@edu.in"]
    assert filter_recipients(parsed, [], []) == []
    assert filter_recipients(parsed, ["EEE"], []) == ["frank@edu.in"]
    assert len(filter_recipients(parsed, ["All"], ["All"])) == 8


def test_multisheet_without_department_column_uses_sheet_names() -> None:
    xlsx = _make_workbook_bytes(
        {
            "Information Technology": [["Name", "Email", "Year"], ["A", "it1@edu.in", "3rd"]],
            "CSE": [["Name", "Email", "Year"], ["B", "cse1@edu.in", "3rd"]],
        }
    )
    parsed = parse_mails_upload(xlsx, "sheets.xlsx")
    assert parsed.has_department is True
    assert parsed.departments == ["CSE", "IT"]
    assert filter_recipients(parsed, ["IT"], ["3rd year"]) == ["it1@edu.in"]


def test_csv_tsv_json_docx_and_text_pdf_formats() -> None:
    # CSV
    csv_parsed = parse_mails_upload(
        b"Email,Branch,Yr\nc1@edu.in,ECE,2nd\nc2@edu.in,EEE,1\n",
        "students.csv",
    )
    assert csv_parsed.departments == ["ECE", "EEE"]
    assert filter_recipients(csv_parsed, ["ECE"], ["2nd year"]) == ["c1@edu.in"]

    # TSV
    tsv_parsed = parse_mails_upload(b"Email\tYear\ns1@edu.in\t2\ns2@edu.in\t4th\n", "list.tsv")
    assert tsv_parsed.has_department is False
    assert tsv_parsed.has_year is True
    assert filter_recipients(tsv_parsed, [], ["2nd year"]) == ["s1@edu.in"]

    # JSON array of objects
    json_bytes = json.dumps(
        [
            {"mail id": "j1@edu.in", "department": "Information Technology", "year": "1st"},
            {"mail id": "j2@edu.in", "department": "CSE", "year": "3rd"},
        ]
    ).encode("utf-8")
    json_parsed = parse_mails_upload(json_bytes, "students.json")
    assert json_parsed.departments == ["CSE", "IT"]
    assert filter_recipients(json_parsed, ["IT"], ["1st year"]) == ["j1@edu.in"]

    # DOCX table
    docx_bytes = _make_docx_table_bytes(
        [
            ["Name", "Email", "Department", "Year"],
            ["Ravi", "ravi@edu.in", "IT", "3rd"],
            ["Sita", "sita@edu.in", "CSE", "1st"],
        ]
    )
    docx_parsed = parse_mails_upload(docx_bytes, "students.docx")
    assert docx_parsed.departments == ["CSE", "IT"]
    assert filter_recipients(docx_parsed, ["IT"], ["3rd year"]) == ["ravi@edu.in"]

    # Text-based PDF
    text_pdf = _make_text_pdf_bytes(
        [
            "IT",
            "pdf1@edu.in, 1st year",
            "Department: CSE",
            "pdf2@edu.in, 2nd year",
        ]
    )
    pdf_parsed = parse_mails_upload(text_pdf, "roster.pdf")
    assert pdf_parsed.departments == ["CSE", "IT"]
    assert filter_recipients(pdf_parsed, ["IT"], ["1st year"]) == ["pdf1@edu.in"]


def test_txt_variants_inline_headings_and_emails_only() -> None:
    # Inline "email, dept, year" and "email - dept"
    txt_inline = (
        b"ravi@gmail.com, IT, 3rd year\n"
        b"anu@gmail.com - CSE, 1st year\n"
        b"ravi@gmail.com, IT, 3rd year\n"
    )
    p1 = parse_mails_upload(txt_inline, "inline.txt")
    assert p1.departments == ["CSE", "IT"]
    assert p1.years == ["1st year", "3rd year"]
    assert p1.duplicate_count == 1
    assert filter_recipients(p1, ["IT"], ["3rd year"]) == ["ravi@gmail.com"]

    # Section headings above emails
    txt_headings = (
        b"IT\n"
        b"3rd year\n"
        b"a@edu.in\n"
        b"Department: CSE\n"
        b"b@edu.in\n"
    )
    p2 = parse_mails_upload(txt_headings, "sections.txt")
    assert filter_recipients(p2, ["CSE"], []) == ["b@edu.in"]
    assert filter_recipients(p2, ["IT"], ["3rd year"]) == ["a@edu.in"]

    # Only emails -> single option "All emails in this file"
    txt_plain = b"one@edu.in\ntwo@edu.in\n"
    p3 = parse_mails_upload(txt_plain, "plain.txt")
    assert p3.only_emails_mode is True
    assert p3.departments == ["All emails in this file"]
    assert p3.years == ["All emails in this file"]
    assert filter_recipients(p3, [], []) == []
    assert filter_recipients(p3, ["All emails in this file"], []) == ["one@edu.in", "two@edu.in"]


def test_content_auto_detection_avoids_manual_picker_and_falls_back_when_no_emails() -> None:
    # Header is non-standard "Contact", but cells contain emails -> auto-detected without picker!
    csv_auto = b"Student,Contact,Branch,Yr\nAlice,alice@edu.in,IT,1st\n"
    parsed_auto = parse_mails_upload(csv_auto, "auto.csv")
    assert parsed_auto.needs_email_mapping is False
    assert filter_recipients(parsed_auto, ["IT"], ["1st year"]) == ["alice@edu.in"]

    # Table with no emails at all -> fails auto-detect cleanly with reason
    csv_no_email = b"Student,Phone,Branch\nAlice,9999999999,IT\n"
    parsed_missing = parse_mails_upload(csv_no_email, "no_emails.csv")
    assert parsed_missing.needs_email_mapping is True
    assert "Could not detect" in parsed_missing.auto_detect_reason


def test_security_rejections_scanned_pdf_fake_files_oversize_and_zip_bomb(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Scanned PDF (blank image/no text) -> exact required message
    blank_pdf = PdfWriter()
    blank_pdf.add_blank_page(width=200, height=200)
    buf_pdf = io.BytesIO()
    blank_pdf.write(buf_pdf)
    with pytest.raises(ValueError, match="This PDF has no readable text; upload a text-based file."):
        parse_mails_upload(buf_pdf.getvalue(), "scanned.pdf")

    # 2. Fake file renamed .xlsx / .docx / .txt
    with pytest.raises(ValueError):
        parse_mails_upload(b"plain text masquerading as xlsx", "fake.xlsx")
    with pytest.raises(ValueError):
        parse_mails_upload(b"plain text masquerading as docx", "fake.docx")
    with pytest.raises(ValueError):
        parse_mails_upload(b"%PDF-1.4\nbinary-disguised-as-txt", "fake.txt")

    # 3. Unsupported extension rejected with short message
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_mails_upload(b"hello", "archive.zip")

    # 4. Oversize > 10 MB rejected
    with pytest.raises(ValueError, match="10 MB"):
        parse_mails_upload(b"x" * (MAX_MAILS_FILE_BYTES + 1), "huge.csv")

    # 5. Zip bomb (> 50 MB uncompressed) rejected cleanly before openpyxl reads it
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", b"<workbook/>")
        zf.writestr("xl/huge.xml", b"A" * (51 * 1024 * 1024))
    with pytest.raises(ValueError, match="50 MB uncompressed"):
        parse_mails_upload(bomb_buf.getvalue(), "bomb.xlsx")

    # 6. XML bomb (<!DOCTYPE / ENTITY>) rejected by defusedxml
    xxe_buf = io.BytesIO()
    with zipfile.ZipFile(xxe_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY xxe "boom">]><workbook>&xxe;</workbook>',
        )
    with pytest.raises(ValueError, match="Unsafe or malformed XML"):
        parse_mails_upload(xxe_buf.getvalue(), "xxe.xlsx")

    # 7. Emails never logged during parsing
    with caplog.at_level(logging.DEBUG):
        parse_mails_upload(b"secret.student@college.edu\n", "secret.txt")
    assert "secret.student@college.edu" not in caplog.text


def test_normalizers_and_uploaded_pdf_validator() -> None:
    assert normalize_department("Information Technology") == "IT"
    assert normalize_year("First") == "1st year"
    assert normalize_year("2027") == "Batch 2027"
    assert normalize_year("") == "Not specified"
    assert (
        format_addressee_from_selection(["IT", "CSE"], ["3rd year"], ["IT", "CSE", "ECE"], ["1st year", "3rd year"])
        == "All the 3rd year students of the Departments of IT and CSE"
    )

    with pytest.raises(ValueError, match="%PDF-"):
        validate_uploaded_pdf(b"not really a pdf", "fake.pdf")

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    enc_buf = io.BytesIO()
    writer.write(enc_buf)
    with pytest.raises(ValueError, match="Encrypted"):
        validate_uploaded_pdf(enc_buf.getvalue(), "locked.pdf")

    big_writer = PdfWriter()
    for _ in range(MAX_PDF_PAGES + 1):
        big_writer.add_blank_page(width=200, height=200)
    big_buf = io.BytesIO()
    big_writer.write(big_buf)
    with pytest.raises(ValueError, match="10-page limit"):
        validate_uploaded_pdf(big_buf.getvalue(), "too_many_pages.pdf")

    valid_bytes = render_circular_pdf_bytes(
        CircularData(
            subject="Valid PDF",
            paragraphs=["All students are informed of the schedule."],
            issue_date="16.12.2026",
            signatory="REGISTRAR",
            addressee="All the Students",
        )
    )
    info = validate_uploaded_pdf(valid_bytes, "Exam_Schedule_2027.pdf")
    assert info.page_count == 1
    assert info.sha256 == hashlib.sha256(valid_bytes).hexdigest()
    assert info.default_subject == "Exam Schedule 2027"
    assert info.page1_preview_png.startswith(b"\x89PNG")
