"""Tests for the list of everyday names. No key, no network."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from section_zero.rag.chunking.headers import context_header, parent_id
from section_zero.rag.generation.names import load_names, names_in, parts_named, records_named

PARSED = Path(__file__).resolve().parents[1] / "data" / "parsed"


def test_only_names_in_the_question_are_explained():
    found = names_in("Does my NPS money count?")
    assert "pension scheme notified by the Central Government" in found
    assert len(found.splitlines()) == 1
    assert names_in("What is the due date for my return?") == ""


@pytest.mark.parametrize("question", ["the npsa form", "a tdsx", "afford"])
def test_a_name_inside_another_word_does_not_count(question):
    assert names_in(question) == ""


def test_case_does_not_matter():
    assert names_in("is hra taxable") and names_in("In the New Regime?")


def test_no_name_is_listed_twice():
    names = [n.lower() for entry in load_names() for n in entry["names"]]
    assert len(names) == len(set(names))


@pytest.mark.skipif(not (PARSED / "act_2025.jsonl").exists(), reason="needs the parsed law")
def test_every_phrase_is_really_in_the_record_it_names():
    texts = {}
    for path in (PARSED / "act_2025.jsonl", PARSED / "rules_2026.jsonl"):
        for line in path.open(encoding="utf-8"):
            record = json.loads(line)
            texts[parent_id(record)] = re.sub(r"\s+", " ", f"{record['heading']} {record['text']}")
    wrong = [e["names"][0] for e in load_names() if e["law_says"] not in texts.get(e["record"], "")]
    assert wrong == []


def test_farm_land_points_to_the_one_part_of_section_2_about_it():
    assert parts_named("Selling farmland near my village") == ["act_2025:2:(22)"]
    assert parts_named("I paid a farmer in cash") == [] and records_named("farm land") == []


@pytest.mark.skipif(not (PARSED / "rules_2026.jsonl").exists(), reason="needs the parsed law")
def test_the_law_says_appendix_ii_is_for_power_companies():
    def text(doc, number):
        rows = map(json.loads, (PARSED / f"{doc}.jsonl").open(encoding="utf-8"))
        return re.sub(r"\s+", " ", next(r["text"] for r in rows if r["number"] == number))

    assert ("undertaking engaged in generation or generation and distribution of power"
            in text("act_2025", "33"))
    assert "allowance under section 33(2)" in text("rules_2026", "25")
    header = context_header({"doc": "rules_2026", "doc_label": "Rules", "kind": "appendix",
                             "number": "Appendix II", "heading": "Rates"})
    assert "power" in header
