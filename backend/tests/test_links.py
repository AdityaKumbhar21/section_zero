"""Tests for finding which provisions mention which. No key, no network."""

from __future__ import annotations

import pytest

from section_zero.rag.ingestion import parse_links
from section_zero.rag.ingestion.parse_links import build_links, find_references


def found(text, doc="act_2025"):
    return [(r.kind, r.number) for r in find_references(text, doc)]


@pytest.mark.parametrize("text,numbers", [
    ("as per section 263(1) for the year", ["263"]),
    ("under section 82 or 83 or 84 of Chapter IV", ["82", "83", "84"]),
    ("sections 29, 35(b)(i), and 36 shall apply", ["29", "35", "36"]),
    ("section 354A shall apply", ["354A"]),
    ("section 263 of this Act applies", ["263"]),
    ("section 22 under the head \"Income from house property\"", ["22"]),
])
def test_our_own_sections_are_found(text, numbers):
    assert [n for _, n in found(text)] == numbers


@pytest.mark.parametrize("text", [
    "section 3(18) of the Merchant Shipping Act, 1958",
    "section 80C of the Income-tax Act, 1961 (43 of 1961)",
    "section 10(15) of the Income- tax Act, 1961",
    "referred to in section 51 of that Act",
    "sub-section (4) of section 17 of the same Act",
    "section 8, read with section 9(2), of the said Act",
    "section 2(h) of the Unit Trust of India (Transfer of Undertaking and Repeal) Act, 2002",
    "section 80-IA(4)(i) of the Act",
    "section 233 of the Bharatiya Nyaya Sanhita, 2023",
])
def test_another_laws_sections_are_dropped(text):
    assert found(text) == []


def test_the_act_to_a_rule_means_the_2025_act():
    assert found("Schedule III [Table: Sl. No. 11] to the Act", "rules_2026") == [("schedule", "III")]


def test_the_act_never_cites_our_rules():
    assert found("rule 8 shall apply") == []
    assert found("rule 8 shall apply", "rules_2026") == [("rule", "8")]


def test_clauses_and_table_rows_are_kept():
    ref = find_references("section 393(1) [Table: Sl. No. 5(ii)]", "act_2025")[0]
    assert (ref.clauses, ref.rows) == ("(1)", ("5",))


@pytest.mark.parametrize("text,rows", [
    ("Schedule III [Table: Sl. Nos. 12 and 13]", ("12", "13")),
    ("Schedule II (Table: Sl. No. 3 or 4)", ("3", "4")),
    ("section 286(1) [Table: Sl. Nos. 1 to 5]", ("1", "2", "3", "4", "5")),
    ("Schedule III", ()),
])
def test_every_row_named_is_kept(text, rows):
    assert find_references(text, "act_2025")[0].rows == rows


def test_a_quantity_after_a_section_is_not_a_section():
    assert found("under section 22 and 30% of the rent") == [("section", "22")]


def test_a_range_marks_the_sections_it_only_implies():
    refs = find_references("sections 26 to 29", "act_2025")
    assert [(r.number, r.in_range) for r in refs] == [
        ("26", False), ("27", True), ("28", True), ("29", False)
    ]


RECORDS = [
    {"doc": "act_2025", "kind": "schedule", "number": "Schedule III", "heading": "Exempt",
     "text": "Any special allowance, to such extent as may be prescribed."},
    {"doc": "rules_2026", "kind": "rule", "number": "279",
     "heading": "Limits for the purposes of Schedule III [Table: Sl. No. 11] to the Act.",
     "text": "279. As in rule 279 and section 999."},
]


def test_a_heading_link_joins_the_rule_to_the_schedule_it_completes():
    links, unmatched = build_links(RECORDS)
    assert [(x["from"], x["to"], x["where"], x["rows"]) for x in links] == [
        ("rules_2026:279", "act_2025:schedule-III", "heading", ["11"])
    ]
    assert [x["to"] for x in unmatched] == ["act_2025:999"]


def test_a_hand_read_exception_that_no_longer_matches_is_an_error(monkeypatch):
    monkeypatch.setattr(parse_links, "NOT_OURS", {("rules_2026:279", "act_2025:5")})
    with pytest.raises(ValueError, match="no longer match"):
        build_links(RECORDS)
