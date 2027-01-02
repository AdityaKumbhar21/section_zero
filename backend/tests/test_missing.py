"""Tests for taking the right law away. No key, no network."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from run_missing import right_records, without  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402


def doc(parent):
    return Document(page_content=parent, metadata={"parent_id": parent})


def test_the_right_law_is_gone_from_the_search_and_from_the_extras():
    found = [doc("act:1"), doc("act:2"), doc("act:3")]
    app = Pipeline(RunnableLambda(lambda _q: found), None, None, "m", 100,
                   lambda _q, _results: [doc("act:2"), doc("act:4")])
    gone = right_records({"expect_record": "act:1", "also_right": ["act:2"]})
    blind = without(app, gone)
    assert [d.page_content for d in blind.retriever.invoke("q")] == ["act:3"]
    assert [d.page_content for d in blind.extras("q", [])] == ["act:4"]
    assert app.retriever.invoke("q") == found
