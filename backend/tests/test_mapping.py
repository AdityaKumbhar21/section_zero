"""Tests for the old-to-new section table, on a small table drawn here. No booklet needed."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_mapping import ADDED, GONE, problems  # noqa: E402
from section_zero.rag.ingestion.parse_mapping import TITLES, Pair, parse  # noqa: E402


def booklet(tmp_path, kind, rows):
    """A page with the same four columns and printed lines as the real table."""
    pdf = pymupdf.open()
    page = pdf.new_page(width=450, height=600)
    page.insert_text((43, 30), f"Mapping - {TITLES[kind]} Income-tax Act, 1961", fontsize=7)
    edges, y = (43, 99, 312, 348, 404), 60
    for x0, x1 in zip(edges, edges[1:]):
        page.draw_line((x0, y), (x1, y))
    for new, title, old in rows:
        tall = 14 * max(1, len(old))
        page.insert_text((47, y + 10), new, fontsize=8)
        page.insert_text((102, y + 10), title, fontsize=8)
        for i, text in enumerate(old):
            page.insert_text((352, y + 10 + 14 * i), text, fontsize=8)
        for x0, x1 in zip(edges, edges[1:]):
            page.draw_line((x0, y + tall), (x1, y + tall))
        for x in edges:
            page.draw_line((x, y), (x, y + tall))
        y += tall
    path = tmp_path / "booklet.pdf"
    pdf.save(path)
    return path


def test_every_old_section_in_a_box_goes_to_the_new_one_beside_it(tmp_path):
    pairs, odd, listed = parse(booklet(tmp_path, "section", [
        ("123", "Life insurance", ["80C", "80CCC"]), ("397", "Tax", ["194-IA"])]))
    assert [(p.old, p.new) for p in pairs] == [
        ("80C", "section 123"), ("80CCC", "section 123"), ("194IA", "section 397")]
    assert listed == {"123", "397"} and not odd


def test_a_group_heading_covers_the_sections_under_it_and_no_more(tmp_path):
    pairs, _, _ = parse(booklet(tmp_path, "section", [
        ("", "1. Registration", ["12A"]), ("332", "Apply", []), ("333", "Switch", []),
        ("[356-360]", "Appeals", []), ("356", "Orders", [])]))
    assert [(p.old, p.new) for p in pairs] == [("12A", "section 332"), ("12A", "section 333")]


def test_a_schedule_keeps_its_row_and_a_range_is_reported_not_guessed(tmp_path):
    pairs, odd, _ = parse(booklet(tmp_path, "schedule", [
        ("Schedule III", "Exempt", []), ("11", "Rent allowance", ["10(13A)"]),
        ("12", "Other", ["192 to 206CB"])]))
    assert [tuple(p[:3]) for p in pairs] == [("10(13A)", "Schedule III", "11")]
    assert len(odd) == 1 and "192 to 206CB" in odd[0]


def test_unsafe_pairs_are_caught():
    records = {"section 1": {"text": "a rule"}, "section 2": {"text": "[***]"},
               "Schedule III": {"text": "11. rent"}}
    bad = problems([Pair("5", "section 9", "", 1), Pair("6", "section 2", "", 1),
                    Pair("7", "Schedule III", "40", 1), Pair("8", "Schedule III", "11", 1)],
                   {"1", "2", "Schedule III"}, records)
    assert len(bad) == 3 and not any(b.startswith("8") for b in bad)


def test_the_audit_penalty_never_points_to_the_crypto_section():
    assert ("271B", "section 446") in GONE and ("271B", "section 428", "") in ADDED
