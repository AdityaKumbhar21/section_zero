"""Tests for the number check. No key, no network."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from section_zero.rag.citations.check import check
from section_zero.rag.citations.figures import in_digits, numbers, unsupported_numbers
from section_zero.schemas.answer import Draft


@pytest.mark.parametrize("text,plain", [
    ("Rs. 1.5 lakh", "rs. 150000"),
    ("₹50,00,000", "₹5000000"),
    ("fifty lakh, ten thousand, 2 crore", "5000000, 10000, 20000000"),
    ("twelve lakh fifty thousand", "1250000"),
    ("twelve lakh one", "1200001"),
    ("twelve lakh one thousand", "1201000"),
    ("two hundred and ten rupees", "210 rupees"),
    ("forty-eight months", "48 months"),
    ("within twelve months", "within 12 months"),
    ("ten per cent of one lakh", "10% of 100000"),
    ("one percent, or one of them", "1%, or one of them"),
    ("by the fifteenth day", "by the 15th day"),
])
def test_amounts_become_plain_digits(text, plain):
    assert in_digits(text) == plain


SLAB = "From Rs. 1200001 to Rs. 1600000 15%"


@pytest.mark.parametrize("statement,wrong", [
    ("Income from Rs. 12,00,001 to 16 lakh is taxed at fifteen per cent.", set()),
    ("Income from twelve lakh one thousand is taxed at 15%.", {"1201000"}),   # the real mistake
    ("Income up to 16 lakh is taxed at 20%.", {"20"}),
    ("From 1 April 2026, under the Income-tax Act, 2025, the rate is 15%.", set()),
    ("One of the rates is 15%, whatever a third party says.", set()),
])
def test_a_number_the_law_does_not_give_is_found(statement, wrong):
    assert unsupported_numbers(statement, SLAB) == wrong


def test_a_statement_with_a_wrong_number_is_removed_but_the_questions_numbers_are_fine():
    source = Document(page_content=SLAB, metadata={
        "chunk_id": "c", "parent_id": "p", "kind": "section", "number": "202",
        "doc_label": "Income-tax Act, 2025"})
    quotes = [{"source": 1, "quote": SLAB}]
    draft = Draft(status="answered", claims=[
        {"text": "On 13 lakh, the top rate is 15%.", "quotes": quotes},
        {"text": "On 13 lakh, the top rate is 25%.", "quotes": quotes}])
    kept, removed = check(draft, [source], "I earn 13 lakh. What is my top rate?")
    assert [c.text for c in kept] == ["On 13 lakh, the top rate is 15%."]
    assert removed[0].reason == "number not in the cited text: 25"


def test_a_date_in_words_is_the_same_as_in_digits():
    assert numbers("the thirty-first of August") == {"31"}
    assert not unsupported_numbers("by the thirty-first of August", "31st August.")
    assert unsupported_numbers("by the thirty-first of August", "30th August.") == {"31"}
