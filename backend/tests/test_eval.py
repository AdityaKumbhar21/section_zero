"""Tests for the scoring harness and the three searches. No API key, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from build_golden import check_questions, kept_questions  # noqa: E402
from run_eval import score, squash  # noqa: E402
from section_zero.rag.retrieval import search  # noqa: E402
from section_zero.rag.retrieval.documents import to_document  # noqa: E402
from section_zero.rag.retrieval.search import (  # noqa: E402
    check_index_matches,
    hybrid_retriever,
    keyword_retriever,
    tokenize,
)


def doc(chunk_id, parent, text):
    return to_document({
        "chunk_id": chunk_id,
        "parent_id": parent,
        "text": text,
        "embed_text": text,
        "n_tokens": 10,
        "doc": "act_2025",
    })


def question(q, record, answer, category="definition"):
    return {
        "question": q,
        "expect_record": record,
        "answer_contains": answer,
        "expect_refusal": False,
        "split": "train",
        "category": category,
    }


# --------------------------------------------------------------- tokenising

def test_punctuation_is_dropped_so_clause_numbers_match():
    """BM25Retriever's default split keeps "(35)" and "asset," whole."""
    assert tokenize("(35) capital asset, defined") == ["35", "capital", "asset", "defined"]


def test_tokenising_is_case_insensitive():
    assert tokenize("Capital GAINS") == ["capital", "gains"]


def test_squash_collapses_whitespace_for_answer_matching():
    assert squash("  a\n  b\t c ") == "a b c"


# ----------------------------------------------------------- keyword search

def test_keyword_search_ranks_the_matching_document_first():
    docs = [
        doc("a:1", "act:1", "capital gains on transfer of a capital asset"),
        doc("a:2", "act:2", "salary income and perquisites of an employee"),
        doc("a:3", "act:3", "depreciation allowance on plant and machinery"),
    ]
    found = keyword_retriever(docs, k=1).invoke("depreciation on machinery")
    assert found[0].metadata["chunk_id"] == "a:3"


def test_keyword_search_returns_at_most_k():
    docs = [doc(f"a:{i}", f"act:{i}", "capital gains asset") for i in range(10)]
    assert len(keyword_retriever(docs, k=3).invoke("capital gains")) == 3


def test_hybrid_trusts_meaning_over_keywords_when_they_disagree(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    by_words = doc("a:1", "act:1", "gift voucher from an employer")
    by_meaning = doc("a:2", "act:2", "sum received without consideration")

    class Store:
        def as_retriever(self, **_kw):
            return RunnableLambda(lambda _q: [by_meaning])

    monkeypatch.setattr(
        search, "keyword_retriever", lambda *_a, **_kw: RunnableLambda(lambda _q: [by_words])
    )

    def top(**kw):
        return hybrid_retriever([], Store(), **kw).invoke("gift")[0].metadata["chunk_id"]

    assert top() == "a:2"
    assert top(keyword_weight=0.9) == "a:1"


# ------------------------------------------------------------------ scoring

def test_a_hit_counts_only_when_the_answer_text_came_back():
    # Enough documents for BM25 to weight terms meaningfully; on two documents
    # its term weighting is degenerate and the ranking is arbitrary.
    docs = [
        doc("a:1", "act:1", "depreciation allowance on plant and machinery"),
        doc("a:2", "act:2", "salary income and perquisites"),
        doc("a:3", "act:3", "capital gains on transfer of a capital asset"),
        doc("a:4", "act:4", "charitable trust registration and approval"),
        doc("a:5", "act:5", "advance tax instalments and due dates"),
    ]
    questions = [
        question("depreciation on machinery", "act:1", "allowance on plant"),
        # right record, but it does not contain the expected answer text
        question("salary perquisites", "act:2", "gratuity on retirement"),
    ]
    result = score(docs, keyword_retriever(docs, k=10), questions)
    assert result["questions"] == 2
    assert result["rates"]["record@1"] == 1.0
    assert result["rates"]["answer@1"] == 0.5
    assert len(result["misses"]) == 1


def test_a_two_place_answer_counts_only_when_both_pieces_came_back():
    first = doc("a:1", "act:1", "exempt to such extent as may be prescribed")
    other = doc("a:2", "act:2", "advance tax")
    second = doc("r:1", "rules:1", "fifty per cent of salary")
    q = question("hra", "act:1", "exempt to such extent") | {
        "also_needs": {"expect_record": "rules:1", "answer_contains": "fifty per cent"}
    }

    class Returns:
        def __init__(self, *found):
            self.found = list(found)

        def invoke(self, _q):
            return self.found

    both = score([], Returns(first, other, second), [q])["rates"]
    assert (both["answer@1"], both["answer@3"]) == (0.0, 1.0)
    assert (both["record@1"], both["record@3"]) == (0.0, 1.0)
    assert score([], Returns(first, other), [q])["rates"]["answer@10"] == 0.0
    assert score([], Returns(first), [q], places=1)["questions"] == 0


def test_refusal_questions_are_not_scored():
    """Refusing is the generation step's job, not retrieval's."""
    docs = [doc("a:1", "act:1", "some text")]
    q = question("Should I switch regimes?", "", "")
    q["expect_refusal"] = True
    assert score(docs, keyword_retriever(docs, k=10), [q])["questions"] == 0


def test_only_the_asked_for_split_and_category_are_scored():
    docs = [doc("a:1", "act:1", "capital gains")]
    held = question("capital gains", "act:1", "capital")
    held["split"] = "holdout"
    rows = [question("capital gains", "act:1", "capital"), held]
    retriever = keyword_retriever(docs, k=10)
    assert score(docs, retriever, rows, split="holdout")["questions"] == 1
    assert score(docs, retriever, rows, categories=["table_row"])["questions"] == 0


def test_the_scorer_accepts_any_retriever():
    """The harness must not know which search it is holding."""
    docs = [doc("a:1", "act:1", "depreciation allowance on plant")]

    class AlwaysFirst:
        def invoke(self, _q):
            return docs

    result = score(docs, AlwaysFirst(), [question("x", "act:1", "allowance on plant")])
    assert result["rates"]["answer@1"] == 1.0


# ------------------------------------------------------- the index guard

class StubStore:
    def __init__(self, count):
        self.client = type("C", (), {"count": lambda *_a, **_k: type("R", (), {"count": count})()})()


def test_an_empty_collection_says_to_build_the_index():
    with pytest.raises(RuntimeError, match="build_index"):
        check_index_matches(StubStore(0), [doc("a:1", "act:1", "x")], "c")


def test_scoring_a_file_the_index_was_not_built_from_is_refused():
    docs = [doc(f"a:{i}", f"act:{i}", "x") for i in range(100)]
    with pytest.raises(RuntimeError, match="different"):
        check_index_matches(StubStore(12), docs, "c")


def test_a_matching_collection_passes():
    docs = [doc(f"a:{i}", f"act:{i}", "x") for i in range(100)]
    check_index_matches(StubStore(100), docs, "c")


# ------------------------------------------------------- the question set

RECORDS = [
    {"doc": "act_2025", "kind": "section", "number": "19", "text": "Standard deduction.\n75000"},
    {"doc": "act_2025", "kind": "schedule", "number": "Schedule III", "text": "Any allowance."},
]


def taxpayer(record, answer, id="t-1"):
    return question("q", record, answer) | {"id": id, "wording": "taxpayer"}


def test_an_answer_found_in_its_record_passes():
    assert check_questions([taxpayer("act_2025:19", "deduction. 75000")], RECORDS) == []
    assert check_questions([taxpayer("act_2025:schedule-III", "any allowance")], RECORDS) == []


def test_an_answer_that_is_not_in_its_record_is_reported():
    problems = check_questions([taxpayer("act_2025:19", "90000")], RECORDS)
    assert "not in act_2025:19" in problems[0]


def test_an_answer_that_two_records_contain_is_reported():
    twin = {**RECORDS[0], "number": "20"}
    problems = check_questions([taxpayer("act_2025:19", "75000")], [*RECORDS, twin])
    assert "also in act_2025:20" in problems[0]


def test_the_second_piece_of_an_answer_is_checked_too():
    q = taxpayer("act_2025:19", "75000") | {
        "also_needs": {"expect_record": "act_2025:schedule-III", "answer_contains": "not there"}
    }
    assert "not in act_2025:schedule-III" in check_questions([q], RECORDS)[0]


def test_a_repeated_id_is_reported():
    rows = [taxpayer("act_2025:19", "75000")] * 2
    assert "used 2 times" in check_questions(rows, RECORDS)[0]


def test_a_rebuild_keeps_only_the_hand_written_questions(tmp_path):
    path = tmp_path / "golden.jsonl"
    rows = [taxpayer("act_2025:19", "75000"), {"id": "s-1", "wording": "source"}]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert [q["id"] for q in kept_questions(path)] == ["t-1"]


def test_wording_filters_what_is_scored():
    docs = [doc("a:1", "act:1", "capital gains")]
    rows = [question("gains", "act:1", "capital"),
            question("gains", "act:1", "capital") | {"wording": "taxpayer"}]
    retriever = keyword_retriever(docs, k=10)
    assert score(docs, retriever, rows)["questions"] == 2
    assert score(docs, retriever, rows, wording="taxpayer")["questions"] == 1
    assert score(docs, retriever, rows, wording="source")["questions"] == 1


def test_a_long_dash_does_not_hide_an_answer():
    assert squash("Laptops — 40") == squash("Laptops\n40")
