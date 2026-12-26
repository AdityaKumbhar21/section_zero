"""Tests for the scoring harness and the three searches. No API key, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from run_eval import score, squash  # noqa: E402
from search import check_index_matches, keyword_retriever, tokenize  # noqa: E402
from section_zero.rag.retrieval.documents import to_document  # noqa: E402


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
