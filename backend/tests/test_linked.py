"""Tests for bringing in the provision that completes a result. No key."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from run_eval import within_budget  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.retrieval import qdrant  # noqa: E402
from section_zero.rag.retrieval.documents import to_document  # noqa: E402
from section_zero.rag.retrieval.linked import (  # noqa: E402
    LinkedRetriever,
    covers,
    load_heading_links,
)


class Fake(Embeddings):
    """Points in the direction of how often each of three words appears."""

    def embed_query(self, text):
        return [1.0 + 9 * text.count(w) for w in ("penalty", "form", "limit")]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def doc(chunk_id, text, **extra):
    parent = ":".join(chunk_id.split(":")[:2])
    return to_document({"chunk_id": chunk_id, "parent_id": parent, "text": text,
                        "embed_text": text, "n_tokens": 100, **extra})


def link(source, target, clauses="", rows=(), **extra):
    return {"from": source, "to": target, "clauses": clauses, "rows": list(rows),
            "where": "heading", "in_range": False, **extra}


DOCS = [
    doc("act:186", "cash receipts limit"),
    doc("act:451", "penalty for section 186"),
    doc("act:393:(6)", "a declaration", chunk_type="subsection", subsection_path="(6)"),
    doc("act:393:(1)", "rates of tax", chunk_type="subsection", subsection_path="(1)–(5)"),
    doc("rules:211:(1)", "the form to use"),
    doc("rules:211:(2)", "the limit on dates"),
]
LINKS = [link("act:451", "act:186"), link("rules:211", "act:393", "(6)")]


@pytest.fixture
def search():
    from qdrant_client import QdrantClient

    conf = Settings(gemini_api_key="x", embedding_dimensions=3)
    client = QdrantClient(":memory:")
    qdrant.ensure_collection(client, conf)
    store = qdrant.build_store(client, conf, Fake())
    store.add_documents(DOCS)

    def run(query, *found):
        base = RunnableLambda(lambda _q: [d for i in found for d in DOCS if d.metadata["chunk_id"] == i])
        out = LinkedRetriever.build(base, store, DOCS, LINKS).invoke(query)
        return [d.metadata["chunk_id"] for d in out]

    return run


def test_the_penalty_section_comes_with_the_section_it_punishes(search):
    assert search("penalty", "act:186") == ["act:186", "act:451"]


def test_a_link_works_from_either_end(search):
    assert search("limit", "act:451") == ["act:451", "act:186"]


def test_a_link_to_a_clause_is_followed_only_from_that_clause(search):
    assert search("form", "act:393:(6)") == ["act:393:(6)", "rules:211:(1)"]
    assert search("form", "act:393:(1)") == ["act:393:(1)"]


def test_from_a_rule_the_named_clause_is_brought_not_its_neighbour(search):
    assert search("rates", "rules:211:(1)") == ["rules:211:(1)", "act:393:(6)"]


def test_a_chunk_already_found_is_not_repeated(search):
    assert search("penalty", "act:186", "act:451") == ["act:186", "act:451"]


def test_a_result_with_no_links_is_left_alone(search):
    assert search("limit") == []


def test_table_rows_must_match():
    row = {"chunk_type": "table_row", "row": "11"}
    assert covers(row, link("a", "b", rows=["11"]))
    assert not covers(row, link("a", "b", rows=["12", "13"]))


def test_only_named_heading_links_are_loaded(tmp_path):
    path = tmp_path / "links.jsonl"
    rows = [LINKS[0], LINKS[0] | {"where": "text"}, LINKS[0] | {"in_range": True}]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert load_heading_links(path) == [LINKS[0]]


def test_the_budget_keeps_results_in_order_until_the_text_runs_out():
    assert within_budget(DOCS, 250) == DOCS[:2]
