"""Tests for the structure-aware chunker.

These use the whitespace-word counter, not tiktoken: the splitting logic must
not depend on which tokenizer measures it, and the tests stay fast and offline.
"""

from __future__ import annotations

import pytest

from section_zero.rag.ingestion import parse_tables as tables
from section_zero.rag.chunking.headers import (
    context_header,
    chunk_id,
    parent_id,
    sentence_case,
    unit_label,
)
from section_zero.rag.chunking.models import DEFINITION, TABLE_ROW, WHOLE
from section_zero.rag.chunking.router import route
from section_zero.rag.chunking.strategies import (
    looks_like_definitions,
    parse_blocks,
    split_subsections,
    strip_unit_prefix,
    SUBSECTION_MARKER,
)
from section_zero.rag.chunking.tokenizers import get_counter
from section_zero.rag.chunking.validate import check

count = get_counter("words")


def record(**over) -> dict:
    base = {
        "doc": "act_2025",
        "doc_label": "Income-tax Act, 2025",
        "kind": "section",
        "number": "99",
        "heading": "A test section.",
        "chapter_number": "CHAPTER IV",
        "chapter_title": "COMPUTATION OF TOTAL INCOME",
        "part_number": "",
        "part_title": "",
        "sub_part_letter": "",
        "sub_part_title": "",
        "text": "99. Some short provision.",
        "footnotes": [],
        "has_table": False,
        "has_image": False,
        "pdf_pages": [1],
        "source_url": "https://example.test",
        "content_hash": "abc",
    }
    base.update(over)
    return base


# --- headers ---------------------------------------------------------------

def test_sentence_case_softens_caps_but_keeps_authored_case():
    assert sentence_case("COMPUTATION OF TOTAL INCOME") == "Computation of total income"
    # Already mixed case: left exactly as the draftsman wrote it.
    assert sentence_case("Income from house property.") == "Income from house property."


def test_sentence_case_keeps_single_letters():
    assert sentence_case("PART A MINERALS") == "Part A minerals"


def test_chapter_roman_numeral_survives():
    header = context_header(record())
    assert "Chapter IV: Computation of total income" in header
    assert "Chapter Iv" not in header


def test_header_is_a_breadcrumb_with_the_trail_last():
    header = context_header(record(), '(35) "demerger"')
    assert header.endswith('(35) "demerger"')
    assert header.startswith("Income-tax Act, 2025 ›")


def test_ids_and_labels_for_schedules_and_rules():
    sched = record(kind="schedule", number="Schedule III")
    assert parent_id(sched) == "act_2025:schedule-III"
    assert unit_label(sched) == "Schedule III"
    rule = record(doc="rules_2026", kind="rule", number="281A")
    assert parent_id(rule) == "rules_2026:281A"
    assert chunk_id(rule, "(2)") == "rules_2026:281A:(2)"


# --- block parsing ----------------------------------------------------------

def test_strip_unit_prefix_exposes_the_first_subsection():
    text = "206. (1)(a) Irrespective of anything\n(2) Next thing."
    assert strip_unit_prefix(text).startswith("(1)(a) Irrespective")


def test_parse_blocks_separates_lead_in_from_items():
    text = "In this Act,—\n(1) first item\ncontinued\n(2) second item"
    lead, blocks = parse_blocks(text, SUBSECTION_MARKER)
    assert lead == "In this Act,—"
    assert [b[0] for b in blocks] == ["1", "2"]
    assert blocks[0][1] == "first item\ncontinued"


def test_looks_like_definitions_needs_quoted_terms():
    quoted = [("1", '"accountant" means a person'), ("2", '"advance tax" means tax'),
              ("3", '"assessee" means a person'), ("4", '"Board" means the Board')]
    assert looks_like_definitions(quoted)
    plain = [("1", "Where an assessee"), ("2", "The amount shall"), ("3", "Nothing applies")]
    assert not looks_like_definitions(plain)


# --- splitting --------------------------------------------------------------

def test_lead_in_is_repeated_into_every_chunk():
    body = "\n".join(f"({i}) " + "word " * 40 for i in range(1, 9))
    pieces = split_subsections("9. In this Act,—\n" + body, budget=120, count=count)
    assert len(pieces) > 1
    assert all(p.text.startswith("In this Act,—") for p in pieces)


def test_definitions_split_one_chunk_per_term():
    body = "\n".join(
        f'({i}) "term{i}" means ' + "word " * 20 for i in range(1, 7)
    )
    pieces = split_subsections("2. In this Act,—\n" + body, budget=80, count=count)
    assert all(p.chunk_type == DEFINITION for p in pieces)
    assert [p.defined_term for p in pieces] == [f"term{i}" for i in range(1, 7)]


def test_an_oversized_lead_in_is_not_repeated_into_every_chunk():
    """Rule 158 sub-rule (7) put two whole tables before its first clause.

    "Everything before the first item" is only a lead-in if it is a sentence, so
    anything over a quarter of the budget goes in once as its own chunk instead
    of being stamped onto each of its 46 siblings (which inflated that rule 15.9x).
    """
    fake_lead = "Some introduction followed by a whole table:\n" + "table cell " * 300
    body = fake_lead + "\n" + "\n".join(f"({c}) " + "word " * 30 for c in "abcdefgh")
    pieces = split_subsections("158. (7) " + body, budget=120, count=count)

    repeats = sum(p.text.count("Some introduction followed by a whole table") for p in pieces)
    assert repeats == 1, f"the oversized lead-in was repeated {repeats} times"
    # And nothing is lost: the clauses are all still there.
    joined = " ".join(p.text for p in pieces)
    assert all(f"({c})" in joined for c in "abcdefgh")


def test_a_short_lead_in_is_still_repeated():
    body = "\n".join(f"({c}) " + "word " * 30 for c in "abcdef")
    pieces = split_subsections("9. (1) For the purposes of this rule,—\n" + body, budget=120, count=count)
    assert len(pieces) > 1
    assert all("For the purposes of this rule,—" in p.text for p in pieces)


def test_opening_text_that_is_not_a_lead_in_is_not_repeated():
    # No trailing dash: ordinary opening prose, which belongs to its own chunk.
    text = "9. This section applies to companies.\n" + "\n".join(
        f"({i}) " + "word " * 40 for i in range(1, 6)
    )
    pieces = split_subsections(text, budget=120, count=count)
    repeated = sum(p.text.count("This section applies to companies.") for p in pieces)
    assert repeated == 1


# --- tables -----------------------------------------------------------------

OWN_LINE = """Lead-in sentence for the table:
TABLE
Sl. No.
Income
Persons
A
B
C
1.
First income
First person
2.
Second income
Second person
Note 1.—A note about the table."""


def test_own_line_table_splits_into_rows_with_notes():
    table = tables.parse_table(OWN_LINE)
    assert table is not None and table.shape == "own-line"
    assert [r.label for r in table.rows] == ["1", "2"]
    assert "First income" in table.rows[0].text
    assert table.notes.startswith("Note 1.")


def test_inline_table_splits_into_rows():
    text = "Lead-in:\nTABLE Sl. No. Asset Period A B C 1. Shares of a company. Two years. 2. Debentures. Three years."
    table = tables.parse_table(text)
    assert table is not None and table.shape == "inline"
    assert [r.label for r in table.rows] == ["1", "2"]


def test_table_is_refused_when_rows_are_out_of_sequence():
    # Schedule VII flattens a conditions cell after the next row, so the labels
    # read 47, 48, 47 -- splitting there would attach text to the wrong row.
    broken = OWN_LINE.replace("2.\nSecond income", "5.\nSecond income")
    assert tables.parse_table(broken) is None


def test_inserted_row_keeps_its_bracket_and_parses():
    text = OWN_LINE.replace("2.\nSecond income", "[2A.\nSecond income")
    table = tables.parse_table(text)
    assert table is not None
    assert [r.label for r in table.rows] == ["1", "2A"]
    assert table.rows[1].bracket == "["


def test_last_row_is_bounded_so_it_cannot_swallow_the_document():
    tail = "\n" + "unrelated following provision. " * 200
    text = (
        "TABLE Sl. No. Population Distance A B C 1. Upto 100000. Two kilometres. "
        "2. More than 1000000. Eight kilometres." + tail
    )
    table = tables.parse_table(text)
    assert table is not None
    assert len(table.rows[-1].text) < 100
    assert "unrelated following provision" in table.tail


# --- routing ----------------------------------------------------------------

def test_short_record_stays_whole_and_keeps_the_bare_parent_id():
    chunks = route(record(), limit=700, count=count)
    assert len(chunks) == 1
    assert chunks[0].chunk_type == WHOLE
    assert chunks[0].chunk_id == "act_2025:99"


def test_short_definitions_list_is_not_split_into_fragments():
    text = '2. (1) In these rules,—\n(a) "Act" means the Income-tax Act, 2025.\n(b) "Form" means a Form in Appendix III.'
    chunks = route(record(number="2", text=text), limit=700, count=count)
    assert len(chunks) == 1


def test_no_chunk_exceeds_the_limit_and_ids_are_unique():
    text = "9. In this Act,—\n" + "\n".join(f"({i}) " + "word " * 80 for i in range(1, 21))
    chunks = route(record(text=text), limit=120, count=count)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 120 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_table_record_produces_row_chunks():
    rec = record(number="Schedule III", kind="schedule", text=OWN_LINE, has_table=True)
    chunks = route(rec, limit=700, count=count)
    assert any(c.chunk_type == TABLE_ROW for c in chunks)
    assert any(c.chunk_id.endswith("row-1") for c in chunks)


def test_content_hash_is_per_chunk_and_parent_hash_is_shared():
    import hashlib

    text = "9. In this Act,—\n" + "\n".join(f"({i}) " + "word " * 80 for i in range(1, 9))
    rec = record(text=text, content_hash="RECORDHASH")
    chunks = route(rec, limit=120, count=count)
    assert len(chunks) > 1

    # Each chunk hashes what is actually embedded, header included.
    assert len({c.content_hash for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.content_hash == hashlib.sha256(c.embed_text.encode("utf-8")).hexdigest()

    # The record's hash is kept separately, so "has the source changed?" and
    # "has this chunk changed?" stay separate questions.
    assert {c.parent_content_hash for c in chunks} == {"RECORDHASH"}


def test_breadcrumb_change_alone_changes_the_content_hash():
    """A heading fix moves no body text, but it does change what gets embedded."""
    before = route(record(), limit=700, count=count)[0]
    after = route(record(heading="A corrected heading."), limit=700, count=count)[0]
    assert before.text == after.text
    assert before.content_hash != after.content_hash


def test_chunk_converts_to_a_langchain_document():
    chunk = route(record(), limit=700, count=count)[0]
    doc = chunk.to_document()
    assert doc.id == chunk.chunk_id
    assert doc.page_content == chunk.embed_text
    assert doc.metadata["number"] == "99"
    assert "text" not in doc.metadata        # body is the page_content, not metadata


# --- eval arms ---------------------------------------------------------------

def test_baseline_strategy_ignores_structure():
    """The control arm: fixed-size cuts only, so no structural chunk types."""
    text = "2. In this Act,—\n" + "\n".join(
        f'({i}) "term{i}" means ' + "word " * 40 for i in range(1, 9)
    )
    rec = record(number="2", text=text)
    structural = route(rec, limit=120, count=count)
    baseline = route(rec, limit=120, count=count, strategy="baseline")

    assert {c.chunk_type for c in structural} == {DEFINITION}
    assert {c.chunk_type for c in baseline} == {"fallback"}
    assert all(c.n_tokens <= 120 for c in baseline)
    assert len({c.chunk_id for c in baseline}) == len(baseline)


def test_no_headers_leaves_the_body_as_the_embedded_text():
    rec = record()
    with_h = route(rec, limit=700, count=count)[0]
    without = route(rec, limit=700, count=count, with_headers=False)[0]

    assert with_h.header and with_h.embed_text != with_h.text
    assert without.header == ""
    assert without.embed_text == without.text
    assert with_h.text == without.text          # same body, different embedded text
    assert with_h.content_hash != without.content_hash


def test_overlap_only_affects_the_recursive_cuts():
    text = "9. " + "word " * 400                 # no structure: recursive splitter
    plain = route(record(text=text), limit=120, count=count, strategy="baseline")
    lapped = route(record(text=text), limit=120, count=count, strategy="baseline", overlap=40)
    assert sum(c.n_tokens for c in lapped) > sum(c.n_tokens for c in plain)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="unknown strategy"):
        route(record(), limit=700, count=count, strategy="nonsense")


# --- validation -------------------------------------------------------------

def test_validation_flags_oversize_and_duplicates():
    rec = record()
    chunks = route(rec, limit=700, count=count)
    chunks.append(chunks[0])                 # a duplicate id
    chunks[0].n_tokens = 10_000              # and an oversize chunk
    failures, _ = check([rec], chunks, limit=700)
    assert any("duplicate" in f for f in failures)
    assert any("over the 700-token limit" in f for f in failures)


def test_validation_flags_dropped_source_text():
    rec = record(text="99. First line.\nA second line that goes missing.")
    chunks = route(rec, limit=700, count=count)
    chunks[0].text = "99. First line."       # drop the second line
    failures, _ = check([rec], chunks, limit=700)
    assert any("missing from the chunks" in f for f in failures)


def test_validation_passes_on_a_clean_build():
    rec = record()
    failures, report = check([rec], route(rec, limit=700, count=count), limit=700)
    assert failures == []
    assert report["chunks"] == 1
