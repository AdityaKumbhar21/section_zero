"""Tests for finding old section numbers in a question. No key, no table file needed."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda
from test_extras import DOCS, LINKS, Fake, doc, ids

from section_zero.core.config import Settings
from section_zero.rag.pipeline import Pipeline
from section_zero.rag.retrieval import qdrant
from section_zero.rag.retrieval.extras import Extras
from section_zero.rag.retrieval.old_sections import OldSections, notes
from section_zero.schemas.answer import Draft

ROWS = [("80C", "section 123", ""), ("80C", "Schedule XV", ""), ("80CCD", "section 124", ""),
        ("80D", "section 126", ""), ("24", "section 22", ""), ("54", "section 82", ""),
        ("54F", "section 86", ""), ("56", "section 92", ""), ("194IA", "section 393", ""),
        ("194J", "section 393", ""), ("9A", "section 9", ""), ("2", "section 2", ""),
        ("10", "section 11", ""), ("10(13A)", "Schedule III", "11"),
        ("10(14)(i)", "Schedule III", "12"), ("10(14)(ii)", "Schedule III", "13"),
        ("138", "section 258", ""), ("8", "section 7", "")]
TABLE = OldSections(ROWS, [str(n) for n in range(1, 537)])


@pytest.mark.parametrize("question,old", [
    ("80C limit", ["80C"]), ("80c or 80d?", ["80C", "80D"]), ("80C/80D", ["80C", "80D"]),
    ("section 80 c", ["80C"]), ("TDS u/s 194-IA", ["194IA"]), ("194 IA", ["194IA"]),
    ("cut under 194JB", ["194J"]), ("80CCD(1B)", ["80CCD"]), ("80ccd1b", ["80CCD"]),
    ("interest u/s24", ["24"]), ("24(b)", ["24"]), ("is 10(13a) gone", ["10(13A)"]),
    ("sections 54, 54F and 56", ["54", "54F", "56"]), ("10(14) allowance", ["10(14)"]),
    ("section 54 of the income tax act", ["54"]),
])
def test_old_sections_are_found_however_they_are_typed(question, old):
    assert [f.old for f in TABLE.find(question)] == old


@pytest.mark.parametrize("question", [
    "a 54 lakh flat", "I am 54", "80 a day", "80L flat", "form 24, form 9A", "GSTR-9A",
    "rule 2(1)", "10(38) gains", "80CCF", "section 138 of the NI Act", "section 8 company",
    "section 54 of the 2025 Act", "section 56 in the new act",
    "section 54 of the Companies Act, 2013",
])
def test_other_numbers_are_left_alone(question):
    assert TABLE.find(question) == []


def test_a_number_in_both_acts_says_so_unless_the_question_does():
    assert "its own section 54" in notes(TABLE.find("section 54"))[0]
    assert "its own" not in notes(TABLE.find("old section 54"))[0]
    assert "its own" not in notes(TABLE.find("section 2"))[0]


def test_the_note_is_plain():
    lines = notes(TABLE.find("80C and 10(14)"))
    assert lines[0] == ("Section 80C of the 1961 Act is now section 123 and Schedule XV of "
                        "the 2025 Act.")
    assert "Schedule III (rows 12 and 13)" in lines[1]


def test_a_missing_table_stops_with_the_command_that_builds_it(tmp_path):
    with pytest.raises(RuntimeError, match="build_mapping.py"):
        OldSections.load(tmp_path / "none.csv", [])


@pytest.fixture
def extras():
    from qdrant_client import QdrantClient

    docs = [*DOCS.values(), doc("act_2025:24", "the 2025 Act's own section"),
            doc("act_2025:schedule-III:a", "11.\nrent penalty"),
            doc("act_2025:schedule-III:b", "12.\npenalty penalty penalty")]
    conf = Settings(gemini_api_key="x", embedding_dimensions=2)
    client = QdrantClient(":memory:")
    qdrant.ensure_collection(client, conf)
    store = qdrant.build_store(client, conf, Fake())
    store.add_documents(docs)
    return Extras(store, docs, LINKS, TABLE)


def test_the_new_section_is_added_then_the_one_with_the_same_number(extras):
    assert ids(extras("section 24 interest", [])) == ["act_2025:22:(2)", "act_2025:24"]


def test_only_the_part_holding_the_table_row_is_added(extras):
    assert ids(extras("10(13A) penalty", [])) == ["act_2025:schedule-III:a"]


def test_the_reader_is_told_and_the_model_is_not():
    seen = []

    def write(prompt):
        seen.append(prompt.to_string())
        return {"parsed": Draft(status="not_covered", claims=[])}

    app = Pipeline(RunnableLambda(lambda _q: []), RunnableLambda(write), None, "fake", 100,
                   old=TABLE)
    assert "section 123" in app.answer("80C limit").old_sections[0]
    assert app.answer("my flat").old_sections == []
    assert all("None in this question." in prompt for prompt in seen)
