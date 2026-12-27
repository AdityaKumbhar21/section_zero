"""Tests for writing and checking answers. No key, no network."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from section_zero.rag.citations.check import check, is_in, label
from section_zero.rag.pipeline import Pipeline
from section_zero.schemas.answer import Draft

RENT = Document(page_content="Section 22 > (1)\n(a) a sum equal to 30% of the\nannual value;", metadata={
    "chunk_id": "act_2025:22:(1)", "parent_id": "act_2025:22", "kind": "section", "number": "22",
    "subsection_path": "(1)", "doc_label": "Income-tax Act, 2025", "n_tokens": 50,
    "text": "(a) a sum equal to 30% of the\nannual value;", "source_url": "https://x", "pdf_pages": [9]})
HRA = Document(page_content="Schedule III > 11\nAny special allowance", metadata={
    "chunk_id": "act_2025:schedule-III:row-11", "parent_id": "act_2025:schedule-III",
    "kind": "schedule", "number": "Schedule III", "row": "11", "subsection_path": "11",
    "doc_label": "Income-tax Act, 2025", "n_tokens": 50, "text": "Any special allowance from employer"})


def draft(*quotes, status="answered"):
    return Draft(status=status, claims=[
        {"text": "Thirty per cent.", "quotes": [{"source": s, "quote": q} for s, q in quotes]}])


def test_a_real_quote_is_kept_and_labelled():
    kept, removed = check(draft((1, "a sum equal to 30% of the annual value")), [RENT])
    assert not removed
    assert kept[0].citations[0].label == "Section 22(1), Income-tax Act, 2025"
    assert kept[0].citations[0].pdf_pages == [9]


@pytest.mark.parametrize("quotes", [
    [(1, "a sum equal to 40% of the annual value")],   # one figure changed
    [(1, "a sum equal to 3")],                         # cut inside a number
    [(2, "a sum equal to 30% of the annual value")],   # another source's words
    [(3, "a sum equal to 30% of the annual value")],   # no such source
    [(0, "a sum equal to 30% of the annual value")],
    [(1, "annual value")],                             # too short to prove anything
    [(1, "a sum equal ... annual value")],             # stitched together
    [(1, "a sum equal to 30%"), (1, "not in the law at all")],
    [],
])
def test_a_claim_without_proof_is_removed(quotes):
    kept, removed = check(draft(*quotes), [RENT, HRA])
    assert kept == [] and [r.text for r in removed] == ["Thirty per cent."]


LIST = """No deduction shall be allowed where the payment is made for— (a) the purchase of
fish; or (b) the products of dairy farming, to the producer; under section 36(4)."""


@pytest.mark.parametrize("quote,ok", [
    ("payment is made for— the products of dairy farming", True),       # opening words + item (b)
    ("the purchase of fish; or the products of dairy farming", True),   # label left out
    ("No deduction shall be allowed", True),
    ("deduction shall be allowed where fish", False),                   # words skipped
    ("the payment is made ... the products of dairy farming", False),
    ("the products of dairy farming; the purchase of fish", False),     # order swapped
    ("to the producer; under section 36(5)", False),                    # wrong sub-section
])
def test_a_quote_may_skip_list_items_but_not_words(quote, ok):
    assert is_in(quote, LIST) is ok


def test_table_rows_are_labelled_by_row():
    assert label(HRA.metadata) == "Schedule III, Sl. No. 11, Income-tax Act, 2025"


def pipeline(reply, seen=None, budget=1000):
    def write(prompt):
        if seen is not None:
            seen.append(prompt.to_string())
        return {"parsed": reply, "parsing_error": "bad json"}

    return Pipeline(RunnableLambda(lambda _q: [RENT, HRA]), RunnableLambda(write), "fake", budget)


def test_an_answer_carries_its_citations_and_the_date_it_applies_from():
    answer = pipeline(draft((1, "a sum equal to 30%"))).answer("Repairs?")
    assert answer.status == "answered" and "1 April 2026" in answer.message


def test_an_answer_with_nothing_proven_is_not_shown():
    answer = pipeline(draft((1, "one hundred per cent of rent"))).answer("Repairs?")
    assert answer.status == "unverified" and answer.claims == []
    assert [r.text for r in answer.removed] == ["Thirty per cent."]


@pytest.mark.parametrize("status", ["not_covered", "advice"])
def test_a_refusal_shows_no_claims(status):
    answer = pipeline(draft((1, "a sum equal to 30%"), status=status)).answer("Which regime?")
    assert answer.status == status and answer.claims == [] and answer.message


def test_the_model_sees_only_the_sources_that_fit():
    seen = []
    pipeline(draft((1, "a sum equal to 30%")), seen, budget=60).answer("Repairs?")
    assert "[1] Section 22" in seen[0] and "[2]" not in seen[0]


def test_a_badly_formed_reply_is_an_error_not_a_refusal():
    with pytest.raises(RuntimeError, match="bad json"):
        pipeline(None).answer("Repairs?")
