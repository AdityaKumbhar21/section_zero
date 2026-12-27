"""The option in section 202(4) is to leave the new regime, never to join it."""

import json
from pathlib import Path

import pytest

from section_zero.rag.citations.regime import wrong_way_round


@pytest.mark.parametrize("statement", [
    "The option to opt for the new tax regime, once exercised, may be withdrawn only once.",
    "For a person with business income, the option for the new tax regime must be exercised by the due date.",
    "You can never choose the new tax regime again.",
    "Your tax is worked out using specific rates unless you choose the new tax regime.",
])
def test_joining_the_new_regime_is_caught(statement):
    assert wrong_way_round(statement)


@pytest.mark.parametrize("statement", [
    "The new tax regime applies automatically unless you exercise an option to choose the old regime.",
    "If you opt out of the new tax regime, you can withdraw that choice only once.",
    "After you withdraw that choice and return to the new regime, you can never opt out of it again.",
    "You do not need to opt for the new tax regime.",
    "The option is to leave the new regime.",
])
def test_the_right_way_round_passes(statement):
    assert not wrong_way_round(statement)


def test_every_labelled_regime_statement():
    rows = map(json.loads, (Path(__file__).parents[1] / "evals/claims.jsonl").open(encoding="utf-8"))
    for row in rows:
        if row["group"] == "regime-shop":
            assert wrong_way_round(row["text"]) is not row["ok"], row["text"]
        elif row["ok"]:
            assert not wrong_way_round(row["text"]), row["text"]
