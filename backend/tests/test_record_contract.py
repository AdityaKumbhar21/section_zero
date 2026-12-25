"""Tests for the record contract: the shape every parser must emit."""

from __future__ import annotations

from section_zero.schemas.record import Record, check_records, summarise


def good(**over) -> dict:
    base = {
        "doc": "act_2025",
        "doc_label": "Income-tax Act, 2025",
        "kind": "section",
        "number": "67",
        "heading": "Capital gains.",
        "text": "67. (1) Any profits or gains arising from the transfer of a capital asset...",
        "chapter_number": "CHAPTER IV",
        "chapter_title": "COMPUTATION OF TOTAL INCOME",
        "content_hash": "abc123",
        "page_count_ok": True,
    }
    base.update(over)
    return base


def test_a_well_formed_record_passes():
    assert check_records([good()]) == []
    assert Record(**good()).number == "67"


def test_unknown_field_is_rejected():
    problems = check_records([good(surprise="value")])
    assert problems and "surprise" in problems[0]


def test_number_must_be_text_not_an_integer():
    """Numbers are text: '281A' and 'Schedule III' are not integers."""
    problems = check_records([good(number=67)])
    assert problems


def test_duplicate_kind_and_number_is_caught():
    problems = check_records([good(), good()])
    assert any("duplicate" in p for p in problems)


def test_missing_heading_text_or_hash_is_caught():
    assert any("no heading" in p for p in check_records([good(heading="  ")]))
    assert any("no text" in p for p in check_records([good(text="")]))
    assert any("no content_hash" in p for p in check_records([good(content_hash="")]))


def test_a_section_without_a_chapter_is_caught():
    problems = check_records([good(chapter_number="")])
    assert any("no chapter" in p for p in problems)


def test_a_rule_without_a_chapter_is_fine():
    """The Rules PDF prints no chapter headers at all."""
    rule = good(doc="rules_2026", doc_label="Income-tax Rules, 2026", kind="rule",
                number="12", chapter_number="", chapter_title="")
    assert check_records([rule]) == []


def test_bad_page_count_is_caught():
    assert any("page count" in p for p in check_records([good(page_count_ok=False)]))


def test_unknown_kind_is_caught():
    assert any("unknown kind" in p for p in check_records([good(kind="chapter")]))


def test_expected_counts_are_enforced():
    problems = check_records([good()], expected={"section": 537})
    assert any("expected 537" in p for p in problems)
    assert check_records([good()], expected={"section": 1}) == []


def test_mixing_two_documents_in_one_file_is_caught():
    other = good(doc="rules_2026", kind="rule", number="12", chapter_number="")
    assert any("more than one doc" in p for p in check_records([good(), other]))


def test_summarise_reports_counts():
    assert "1 records" in summarise([good()])
    assert "section=1" in summarise([good()])
