"""Tests for email parsing, normalization, validation, and deduplication."""

from __future__ import annotations

import io

import openpyxl
import pytest

from db import (
    is_valid_email,
    normalize_email,
    parse_csv_emails,
    parse_emails,
    parse_excel_emails,
    parse_recipient_file,
)


def test_parse_emails_mixed_separators_and_dedupe() -> None:
    raw = (
        "Alice@College.EDU, bob@college.edu;  CHARLIE@college.edu\n"
        "alice@college.edu\tBob@College.edu  <dana@college.edu> "
        '"eve@college.edu"'
    )
    result = parse_emails(raw)

    assert result.valid == [
        "alice@college.edu",
        "bob@college.edu",
        "charlie@college.edu",
        "dana@college.edu",
        "eve@college.edu",
    ]
    assert result.invalid == []
    assert result.duplicate_count == 2


def test_parse_emails_rejects_invalid_entries() -> None:
    raw = (
        "valid.user+tag@dept.edu, not-an-email, @missinglocal.com, "
        "missingdomain@, bad..dots@example.com, .lead@example.com, "
        "nodot@localhost, ok@sub.domain.org"
    )
    result = parse_emails(raw)

    assert result.valid == ["valid.user+tag@dept.edu", "ok@sub.domain.org"]
    assert result.invalid == [
        "not-an-email",
        "@missinglocal.com",
        "missingdomain@",
        "bad..dots@example.com",
        ".lead@example.com",
        "nodot@localhost",
    ]
    assert result.duplicate_count == 0


def test_parse_emails_empty_input() -> None:
    result = parse_emails("   , ; \n\t ")
    assert result.valid == []
    assert result.invalid == []
    assert result.duplicate_count == 0


def test_parse_csv_emails_extracts_valid_cells_and_warns_invalid() -> None:
    csv_bytes = (
        "\ufeffName,Email,Department\n"
        "Alice,Alice.Student@College.edu,IT\n"
        "Bob,bob@college.edu;alice.student@college.edu,IT\n"
        "Charlie,invalid-email,CSE\n"
    ).encode("utf-8")

    result = parse_csv_emails(csv_bytes)

    assert result.valid == ["alice.student@college.edu", "bob@college.edu"]
    assert result.duplicate_count == 1
    assert "invalid-email" in result.invalid
    assert "Name" in result.invalid


def test_normalize_and_is_valid_email() -> None:
    assert normalize_email("  <User@Example.COM> ") == "user@example.com"
    assert is_valid_email("user@example.com") is True
    assert is_valid_email("bad@domain") is False


def test_parse_excel_emails_and_unified_file_dispatch() -> None:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Students"
    ws1.append(["Name", "Email"])
    ws1.append(["Alice", "Alice@College.EDU"])
    ws1.append(["Bob", "bob@college.edu;alice@college.edu"])
    ws1.append(["Charlie", "not-an-email"])

    ws2 = wb.create_sheet("Faculty")
    ws2.append(["Prof@College.EDU"])

    buf = io.BytesIO()
    wb.save(buf)
    xlsx_bytes = buf.getvalue()

    res_xlsx = parse_excel_emails(xlsx_bytes)
    assert res_xlsx.valid == [
        "alice@college.edu",
        "bob@college.edu",
        "prof@college.edu",
    ]
    assert res_xlsx.duplicate_count == 1
    assert "not-an-email" in res_xlsx.invalid

    assert parse_recipient_file(xlsx_bytes, "recipients.xlsx").valid == res_xlsx.valid
    assert parse_recipient_file(b"email\nx@edu.in\n", "list.csv").valid == ["x@edu.in"]
    txt_res = parse_recipient_file(
        b"First@Edu.in, second@edu.in; bad-entry\nfirst@edu.in\n", "emails.txt"
    )
    assert txt_res.valid == ["first@edu.in", "second@edu.in"]
    assert txt_res.duplicate_count == 1
    assert txt_res.invalid == ["bad-entry"]

    with pytest.raises(ValueError):
        parse_recipient_file(b"dummy", "old.xls")

    with pytest.raises(ValueError):
        parse_recipient_file(b"dummy", "notes.pdf")
