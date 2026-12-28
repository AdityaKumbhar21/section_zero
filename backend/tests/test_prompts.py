"""Tests for comparing prompt versions. No key, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[1] / "evals"
sys.path.insert(0, str(EVALS))

from prompt_versions import QuotesFirst, build, from_quotes_first  # noqa: E402
from run_prompts import points_made  # noqa: E402


def test_a_point_marked_first_must_be_in_the_first_statement():
    point = [{"first": True, "any": ["^yes"], "none": ["cannot"]}]
    assert points_made(point, [{"text": "Yes, you can."}]) == [True]
    assert points_made(point, [{"text": "It depends."}, {"text": "Yes."}]) == [False]
    assert points_made(point, [{"text": "Yes, but you cannot."}]) == [False]
    assert points_made(point, []) == [False]


def test_evidence_numbers_become_quotes_and_a_wrong_number_fails_the_check():
    draft, labels = from_quotes_first(QuotesFirst(
        evidence=[{"number": 1, "source": 4, "quote": "some words here", "settles": "it"}],
        status="answered",
        statements=[{"evidence": [1, 9], "text": "Yes.", "label": "main"}]))
    assert [q.source for q in draft.claims[0].quotes] == [4, 0] and labels == ["main"]


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_a_mode_changes_only_the_reader_block(name):
    def system(mode):
        filled = build(name, mode).prompt.invoke({"sources": "S", "question": "Q", "names": "N"})
        text = filled.messages[0].content
        before, rest = text.split("<reader>")
        return before + rest.split("</reader>")[1]

    assert system("taxpayer") == system("ca")


def test_version_d_changes_only_the_reader_part_and_is_told_the_names():
    def filled(mode):
        return build("d", mode).prompt.invoke({"sources": "S", "question": "Q", "names": "NPS is"})

    taxpayer, ca = (filled(m).messages[0].content.split("## ") for m in ("taxpayer", "ca"))
    assert [i for i, (a, b) in enumerate(zip(taxpayer, ca)) if a != b] == [1]
    assert "NPS is" in filled("ca").messages[1].content


def test_quotes_first_asks_for_evidence_before_the_status():
    assert list(QuotesFirst.model_fields) == ["evidence", "status", "statements"]


def test_every_checklist_entry_is_a_real_question():
    points = json.loads((EVALS / "key_points.json").read_text(encoding="utf-8"))
    ids = {json.loads(line)["id"] for line in (EVALS / "golden.jsonl").open(encoding="utf-8")}
    assert {k for k in points if not k.startswith("_")} <= ids


@pytest.mark.parametrize("mode", ["taxpayer", "ca"])
def test_version_e_has_its_four_parts_in_order_and_gets_the_names(mode):
    text = build("e", mode).prompt.invoke(
        {"sources": "[1] a rule", "question": "why?", "names": '- "HRA" means x'}).to_string()
    parts = ["# 1. Role", "# 2. What to do with the data", "# 3. Answer format",
             "# 4. Guardrails", "[1] a rule", '"HRA" means x', "why?"]
    assert [text.index(p) for p in parts] == sorted(text.index(p) for p in parts)


def test_the_app_uses_version_e():
    blank = {"sources": "S", "question": "Q", "names": "N"}
    app, e, old = (build(n).prompt.invoke(blank).to_string() for n in ("current", "e", "old"))
    assert app == e != old
