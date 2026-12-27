"""Tests for rebuilding the depreciation tables from page positions."""

from __future__ import annotations

from section_zero.rag.chunking.router import route
from section_zero.rag.chunking.validate import check
from section_zero.rag.ingestion.parse_rate_tables import parse_rate_table
from section_zero.rag.ingestion.pdf_text import Line

RATE_X = 485.3


def page(*rows):
    """Rows of (y, (x, text), ...) as the parser receives them."""
    return [Line(text, 8.5, x, y) for y, *cells in rows for x, text in cells]


HEADER = (
    (10.0, (27, "S. No."), (76, "Assets"), (RATE_X, "Percentage")),
    (24.0, (27, "(1)"), (273, "(2)"), (RATE_X, "(3)")),
)


def parse(*rows, text=None):
    lines = page(*HEADER, *rows)
    return parse_rate_table([lines], text or " ".join(ln.text for ln in lines))


def test_an_item_carries_its_headings_and_its_rate():
    table = parse(
        (40.0, (27, "III"), (76, "Machinery")),
        (54.0, (40, "3"), (55, "(i)"), (76, "Aeroplanes"), (RATE_X, "40")),
        (68.0, (55, "(vi)"), (76, "Pollution control, being—")),
        (82.0, (76, "(a)"), (93, "Felt filters"), (RATE_X, "30")),
        (96.0, (27, "IV"), (55, "Ships"), (RATE_X, "20")),
    )
    got = [(r["path"], r["under"], r["rate"]) for r in table["rows"]]
    assert got == [
        ("III(3)(i)", ["III Machinery", "3"], "40"),
        ("III(3)(vi)(a)", ["III Machinery", "3", "(vi) Pollution control, being—"], "30"),
        ("IV", [], "20"),
    ]


def test_a_wrapped_line_joins_its_item_and_a_new_row_does_not():
    lines = page(*HEADER, (40.0, (27, "1."), (76, "Buildings for"), (RATE_X, "5")),
                 (49.5, (76, "homes")), (63.3, (27, "2."), (76, "Others"), (RATE_X, "10")))
    # The PDF's own text order puts the rate after the wrapped line.
    text = "S. No. Assets Percentage (1)(2)(3) 1. Buildings for homes 5 2. Others 10"
    rows = parse_rate_table([lines], text)["rows"]
    assert [(r["text"], r["rate"]) for r in rows] == [
        ("1. Buildings for homes", "5"), ("2. Others", "10")]


def test_cells_of_one_row_may_differ_slightly_in_height():
    table = parse((40.49, (76, "Computers"), (RATE_X, "40")), (54.0, (27, "2."), (76, "Ships"), (RATE_X, "20")))
    assert table is not None
    lines = page((10.0, (27, "S. No."), (76, "Assets"), (RATE_X, "Percentage")),
                 (24.51, (27, "(1)")), (24.52, (273, "(2)")), (24.49, (RATE_X, "(3)")),
                 (40.0, (27, "1."), (76, "Ships"), (RATE_X, "20")))
    assert parse_rate_table([lines], "S. No. Assets Percentage (1)(2)(3) 1. Ships 20")


def test_a_rated_item_is_not_a_heading_for_the_next():
    """Appendix II indents "Underground cable" below the rated "Batteries"."""
    table = parse((40.0, (27, "(h)"), (60, "Batteries"), (RATE_X, "33.4")),
                  (54.0, (43, "(i)"), (60, "Underground cable"), (RATE_X, "5.27")))
    assert [r["under"] for r in table["rows"]] == [[], []]


def test_an_item_without_a_rate_is_refused():
    assert parse((40.0, (27, "1."), (76, "Ships"), (RATE_X, "20")),
                 (54.0, (27, "2."), (76, "Books"))) is None


def test_a_reading_that_does_not_reproduce_the_text_is_refused():
    row = (40.0, (27, "1."), (76, "Ships"), (RATE_X, "20"))
    assert parse(row) is not None
    assert parse(row, text="S. No. Assets Percentage (1)(2)(3) 1. Ships 25") is None


def appendix(rows):
    return {"doc": "rules_2026", "doc_label": "Rules", "kind": "appendix",
            "number": "Appendix I", "heading": "RATES", "content_hash": "x",
            "text": " ".join(f"{r['text']} {r['rate']}" for r in rows), "rate_rows": rows}


def rate_row(text, rate, under=("III Machinery",), path="III(1)"):
    return {"part": "", "columns": "Assets | Percentage", "under": list(under),
            "path": path, "text": text, "rate": rate}


def words(text):
    return len(text.split())


def test_items_under_one_heading_share_a_chunk_that_names_it():
    long = " word" * 25
    record = appendix([rate_row("(a) Filters" + long, "40", path="III(a)"),
                       rate_row("(b) Boilers" + long, "30", path="III(b)"),
                       rate_row("(1) Tugs" + long, "20", under=["IV Ships"], path="IV(1)")])
    chunks = route(record, 85, words)
    assert [c.row for c in chunks] == ["III(a)–III(b)", "IV(1)"]
    assert "III Machinery" in chunks[0].text and "III Machinery" not in chunks[1].text
    assert check([record], chunks, 85)[0] == []


def test_a_split_group_repeats_its_heading_and_keeps_pairs_together():
    record = appendix([rate_row(f"({i}) " + "word " * 20 + "end", "40", path=f"III({i})")
                       for i in range(12)])
    chunks = route(record, 120, words)
    assert len(chunks) > 1
    assert all("III Machinery" in c.text for c in chunks)
    assert check([record], chunks, 120)[0] == []


def test_the_size_only_baseline_is_not_held_to_the_row_check():
    record = appendix([rate_row("(a) Filters", "40")])
    chunks = route(record, 700, words, strategy="baseline")
    assert check([record], chunks, 700)[0] == []


def test_validation_fails_if_an_asset_loses_its_rate():
    record = appendix([rate_row("(a) Filters", "40")])
    chunks = route(record, 700, words)
    chunks[0].text = chunks[0].text.replace("— 40", "")
    assert any("not with its rate" in f for f in check([record], chunks, 700)[0])
