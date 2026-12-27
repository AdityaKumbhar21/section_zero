"""Tests that numbers printed in the PDF reach the parsed records."""

from __future__ import annotations

import pytest

from section_zero.rag.ingestion import parse_act_pdf, parse_rules_pdf
from section_zero.rag.ingestion.check_source import check_against_pdf
from section_zero.rag.ingestion.pdf_text import is_marker

BODY, SMALL = 8.5, 7.1


class FakePage:
    """A page whose lines are (text, font size) pairs."""

    def __init__(self, *lines):
        self.lines = lines

    def get_text(self, kind="text"):
        assert kind == "dict"
        return {"blocks": [{"lines": [
            {"spans": [{"text": t, "size": s}], "bbox": (0, 0, 0, 0)} for t, s in self.lines
        ]}]}


def record(text, **over):
    return {"kind": "appendix", "number": "Appendix I", "heading": "RATES",
            "text": text, "footnotes": [], "pdf_pages": [1], **over}


def test_size_separates_a_footnote_marker_from_a_rate():
    assert is_marker("5", SMALL) and is_marker("3a", SMALL)
    assert not is_marker("5", BODY)
    assert not is_marker("2025", SMALL)


@pytest.mark.parametrize("parser", [parse_act_pdf, parse_rules_pdf])
def test_parsers_keep_table_numbers_and_drop_markers(parser):
    page = FakePage(("Wooden structures", BODY), ("40", BODY), ("3", SMALL),
                    ("Income Tax Department", BODY), ("Page 1 of 2", BODY))
    body, k, n, markers = parser.page_lines(page)
    assert body == ["Wooden structures", "40"]
    assert (k, n, markers) == (1, 2, 1)


@pytest.mark.parametrize("parser", [parse_act_pdf, parse_rules_pdf])
def test_splitting_footnotes_does_not_drop_numbers(parser):
    body, notes = parser.split_footnotes(["Books", "40", "1. Sub. by Act No. 4 of 2026."])
    assert body == ["Books", "40"]
    assert notes == ["1. Sub. by Act No. 4 of 2026."]


def test_a_complete_record_passes_and_markers_are_not_expected():
    pdf = [FakePage(("RATES", BODY), ("Books", BODY), ("40", BODY), ("2", SMALL),
                    ("Page 1 of 1", BODY))]
    assert check_against_pdf([record("Books\n40")], pdf) == []


def test_a_lost_number_is_reported_even_if_another_copy_survives():
    pdf = [FakePage(("Books", BODY), ("40", BODY), ("Ships", BODY), ("40", BODY))]
    problems = check_against_pdf([record("Books\n40\nShips")], pdf)
    assert len(problems) == 1 and "40 (x1)" in problems[0]


def test_a_page_in_no_record_is_reported():
    pdf = [FakePage(("Books", BODY)), FakePage(("Ships", BODY))]
    assert check_against_pdf([record("Books")], pdf) == ["PDF pages in no record: [2]"]


def test_only_the_title_block_of_the_first_unit_is_exempt():
    pdf = [FakePage(("[30 OF 2025]*", BODY), ("Short title.", BODY), ("1. In 2026", BODY))]
    first = record("1. In 2026", kind="section", number="1", heading="Short title.")
    assert check_against_pdf([first], pdf) == []
    problems = check_against_pdf([{**first, "text": "1. In"}], pdf)
    assert len(problems) == 1 and "2026" in problems[0]
