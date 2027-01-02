"""Tests for writing and checking answers. No key, no network."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from section_zero.rag.citations.check import check, is_in, label
from section_zero.rag.citations.meaning import Verdicts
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
    ("the payment is made for-(a) the purchase of fish", True),         # hyphen for a dash
    ("the purchase of fish; or ... to the producer", True),             # items skipped with dots
    ("the purchase of fish; and ... to the producer", False),           # "or" became "and"
    ("No deduction ... to the producer", False),                        # dots hiding words
    ("under section 36(5)", False),
])
def test_a_quote_may_skip_list_items_but_not_words(quote, ok):
    assert is_in(quote, LIST) is ok


def test_table_rows_are_labelled_by_row():
    assert label(HRA.metadata) == "Schedule III, Sl. No. 11, Income-tax Act, 2025"


def verdicts(*names):
    return Verdicts(verdicts=[{"statement": n, "reason": "because", "verdict": v}
                              for n, v in enumerate(names, 1)])


def pipeline(reply, seen=None, budget=1000, judged=None):
    def write(prompt):
        if seen is not None:
            seen.append(prompt.to_string())
        return {"parsed": reply, "parsing_error": "bad json"}

    def judge(prompt):
        return {"parsed": judged or verdicts("supported"), "parsing_error": None}

    return Pipeline(RunnableLambda(lambda _q: [RENT, HRA]), RunnableLambda(write),
                    RunnableLambda(judge), "fake", budget)


def two_claims():
    quote = [{"source": 1, "quote": "a sum equal to 30%"}]
    return Draft(status="answered", claims=[{"text": "Yes, 30%.", "quotes": quote},
                                            {"text": "No bills needed.", "quotes": quote}])


def test_a_statement_that_does_not_follow_is_removed_with_the_reason():
    answer = pipeline(two_claims(), judged=verdicts("supported", "unsupported")).answer("Repairs?")
    assert [c.text for c in answer.claims] == ["Yes, 30%."]
    assert answer.removed[0].reason == "unsupported: because"


def test_if_the_direct_answer_is_wrong_nothing_is_shown():
    answer = pipeline(two_claims(), judged=verdicts("contradicted", "supported")).answer("Repairs?")
    assert answer.status == "unverified" and answer.claims == [] and len(answer.removed) == 2


@pytest.mark.parametrize("bad", [
    {"text": "No.", "quotes": [{"source": 1, "quote": "not in the law at all"}]},
    {"text": "No, 40%.", "quotes": [{"source": 1, "quote": "a sum equal to 30%"}]},
])
def test_conditions_are_not_shown_without_the_direct_answer(bad):
    """Live, "you cannot claim HRA" was cut and its conditions read like a yes."""
    good = {"text": "30% is the limit.", "quotes": [{"source": 1, "quote": "a sum equal to 30%"}]}
    answer = pipeline(Draft(status="answered", claims=[bad, good])).answer("Repairs?")
    assert answer.status == "unverified" and answer.claims == [] and len(answer.removed) == 2
    answer = pipeline(Draft(status="answered", claims=[good, bad])).answer("Repairs?")
    assert [c.text for c in answer.claims] == ["30% is the limit."]


def test_a_statement_the_checker_skipped_is_not_shown():
    answer = pipeline(two_claims(), judged=verdicts("supported")).answer("Repairs?")
    assert [r.reason for r in answer.removed] == ["unsupported: not checked"]


def test_the_checker_sees_the_whole_cited_text_but_not_other_sources():
    seen = []

    def judge(prompt):
        seen.append(prompt.to_string())
        return {"parsed": verdicts("supported")}

    p = pipeline(draft((1, "a sum equal to 30%")))
    p.checker = RunnableLambda(judge)
    p.answer("Repairs?")
    assert "annual value" in seen[0] and "special allowance" not in seen[0]


def test_the_checker_is_told_the_everyday_names_in_the_question():
    seen = []

    def judge(prompt):
        seen.append(prompt.to_string())
        return {"parsed": verdicts("supported")}

    p = pipeline(draft((1, "a sum equal to 30%")))
    p.checker = RunnableLambda(judge)
    p.answer("Is HRA taxable?")
    p.answer("Repairs?")
    assert "house rent allowance" in seen[0] and "EVERYDAY NAMES\n" not in seen[1]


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


def retrying(*drafts, judged=()):
    """A pipeline whose writer and checker give these replies in turn, and what they saw."""
    prompts, replies, judgements = [], iter(drafts), iter(judged)

    def write(prompt):
        prompts.append(prompt)
        return {"parsed": next(replies), "parsing_error": "bad json"}

    p = pipeline(None)
    p.writer = RunnableLambda(write)
    p.checker = RunnableLambda(lambda _p: {"parsed": next(judgements, verdicts("supported"))})
    return p, prompts


GOOD, FAKE = draft((1, "a sum equal to 30%")), draft((1, "one hundred per cent of rent"))


def test_a_failed_answer_is_rewritten_once_and_checked_again():
    p, prompts = retrying(two_claims(), GOOD, judged=[verdicts("contradicted", "supported")])
    answer = p.answer("Repairs?")
    assert answer.status == "answered" and [c.text for c in answer.claims] == ["Thirty per cent."]
    assert answer.removed == [] and len(answer.first_try) == 2
    first, second = (x.to_messages() for x in prompts)
    assert second[:2] == first and len(second) == 4
    # Told what was wrong with the main statement, not that the sound one was held back.
    assert "contradicted: because" in second[3].content
    assert "No bills needed." not in second[3].content


@pytest.mark.parametrize("second", [
    FAKE, draft(status="not_covered"), draft(status="advice"), Draft(status="answered", claims=[])])
def test_a_second_failure_is_withheld_and_never_retried(second):
    p, prompts = retrying(FAKE, second, GOOD)
    answer = p.answer("Repairs?")
    assert answer.status == "unverified" and answer.claims == [] and len(prompts) == 2


@pytest.mark.parametrize("first,judged", [
    (GOOD, []), (draft(status="not_covered"), []), (draft(status="advice"), []),
    (two_claims(), [verdicts("supported", "unsupported")])])
def test_no_rewrite_when_the_main_statement_stands_or_the_model_declined(first, judged):
    p, prompts = retrying(first, judged=judged)
    assert p.answer("Repairs?").first_try == [] and len(prompts) == 1


def test_an_outage_during_the_rewrite_is_an_error():
    p, _ = retrying(FAKE, None)
    with pytest.raises(RuntimeError, match="bad json"):
        p.answer("Repairs?")


def test_the_regime_exception_is_in_the_prompt_and_still_forbids_picking():
    from section_zero.rag.generation.prompt import SYSTEM
    assert "which tax regime to choose" in SYSTEM and "Never say which option is better" in SYSTEM
    assert "gives up most deductions and exemptions" in SYSTEM


def test_the_checker_sees_every_part_of_a_cited_section():
    """202(4) alone reads like an option to join the new regime; 202(1) shows it is not."""
    seen = []
    part = RENT.model_copy(update={"page_content": "Section 22 > (2)\nthe other part", "metadata": {
        **RENT.metadata, "chunk_id": "act_2025:22:(2)"}})
    p = pipeline(draft((1, "a sum equal to 30%")))
    p.retriever = RunnableLambda(lambda _q: [RENT, part, HRA])

    def judge(prompt):
        seen.append(prompt.to_string())
        return {"parsed": verdicts("supported")}

    p.checker = RunnableLambda(judge)
    p.answer("Repairs?")
    assert "the other part" in seen[0] and "special allowance" not in seen[0]


def test_advice_is_never_pushed_into_an_answer():
    """A retry for regime questions once turned a correct "advice" into an answer."""
    p, prompts = retrying(draft(status="advice"), GOOD)
    assert p.answer("Plan my savings under the new regime").status == "advice" and len(prompts) == 1


def test_the_model_is_told_the_everyday_names_in_the_question():
    p, prompts = retrying(GOOD, GOOD)
    p.answer("How much HRA is tax free?")
    p.answer("Repairs?")
    assert '"HRA" means' in prompts[0].to_string()
    assert "None in this question." in prompts[1].to_string()


def test_the_scoring_helpers_can_be_joined_to_a_prompt():
    import sys
    from pathlib import Path

    from langchain_core.rate_limiters import InMemoryRateLimiter

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
    from run_fresh import Paced
    from run_prompts import Replay

    pace = InMemoryRateLimiter(requests_per_second=1000, check_every_n_seconds=0.001)
    p = pipeline(draft((1, "a sum equal to 30%")))
    p.checker = Paced(p.checker, pace)
    assert p.answer("Repairs?").status == "answered"
    p.checker = Replay([], {})
    assert p.answer("Repairs?").status == "unverified"  # an unchecked statement is never shown
