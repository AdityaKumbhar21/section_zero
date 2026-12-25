"""Tests for the scoring harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from run_eval import BM25, score_file, tokenize  # noqa: E402


def test_bm25_ranks_the_matching_document_first():
    docs = [
        tokenize("capital gains on the transfer of a capital asset"),
        tokenize("salary income and perquisites of an employee"),
        tokenize("depreciation allowance on plant and machinery"),
    ]
    index = BM25(docs)
    assert index.top(tokenize("depreciation on machinery"), 1) == [2]
    assert index.top(tokenize("perquisites"), 1) == [1]


def test_bm25_ignores_terms_it_has_never_seen():
    index = BM25([tokenize("one two three")])
    assert index.top(tokenize("absent"), 3) == []


def chunk(chunk_id: str, parent: str, text: str) -> dict:
    return {"chunk_id": chunk_id, "parent_id": parent, "text": text, "embed_text": text}


def test_score_file_counts_a_hit_only_when_the_answer_text_came_back(tmp_path: Path):
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        "\n".join(
            json.dumps(c)
            for c in [
                chunk("a:1", "act:1", "depreciation allowance on plant and machinery"),
                chunk("a:2", "act:2", "salary income and perquisites"),
            ]
        ),
        encoding="utf-8",
    )
    questions = [
        {   # the answer text is present in the top result
            "question": "depreciation on machinery",
            "expect_record": "act:1",
            "answer_contains": "allowance on plant",
            "expect_refusal": False,
            "split": "train",
            "category": "definition",
        },
        {   # the right record comes back, but it does not contain the answer text
            "question": "salary perquisites",
            "expect_record": "act:2",
            "answer_contains": "gratuity on retirement",
            "expect_refusal": False,
            "split": "train",
            "category": "definition",
        },
    ]
    result = score_file(chunks, questions, split=None)
    assert result["questions"] == 2
    assert result["rates"]["record@1"] == 1.0      # both records ranked first
    assert result["rates"]["answer@1"] == 0.5      # only one contained the answer
    assert len(result["misses"]) == 1


def test_refusal_questions_are_not_scored(tmp_path: Path):
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(json.dumps(chunk("a:1", "act:1", "some text")), encoding="utf-8")
    questions = [
        {"question": "Should I switch regimes?", "expect_record": "", "answer_contains": "",
         "expect_refusal": True, "split": "train", "category": "refusal"}
    ]
    assert score_file(chunks, questions, split=None)["questions"] == 0
