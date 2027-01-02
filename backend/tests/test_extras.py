"""Tests for adding the provisions the search results point to. No key."""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from section_zero.core.config import Settings
from section_zero.rag.embeddings.gemini import PacedEmbeddings
from section_zero.rag.generation.names import records_named
from section_zero.rag.pipeline import Pipeline
from section_zero.rag.retrieval import qdrant
from section_zero.rag.retrieval.documents import to_document
from section_zero.rag.retrieval.extras import MOST, ROOM, Extras
from section_zero.schemas.answer import Draft


class Fake(Embeddings):
    """Points in the direction of how often each of two words appears."""

    def embed_query(self, text):
        return [1.0 + 9 * text.count(w) for w in ("penalty", "interest")]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def doc(chunk_id, text, tokens=100):
    return to_document({"chunk_id": chunk_id, "parent_id": ":".join(chunk_id.split(":")[:2]),
                        "text": text, "embed_text": text, "n_tokens": tokens})


def link(source, target):
    return {"from": source, "to": target, "clauses": "", "rows": [], "where": "heading",
            "in_range": False}


DOCS = {d.metadata["chunk_id"]: d for d in [
    doc("act_2025:186", "cash receipts"), doc("act_2025:451", "penalty for section 186"),
    doc("act_2025:160", "a form"), doc("act_2025:161", "another form"),
    doc("act_2025:162", "a third form"), doc("act_2025:900", "a long penalty", ROOM + 1),
    doc("act_2025:22:(1)", "rent"), doc("act_2025:22:(2)", "interest on a loan")]}
LINKS = [link(f"act_2025:{n}", "act_2025:186") for n in (451, 160, 161, 162, 900)]


@pytest.fixture
def extras():
    from qdrant_client import QdrantClient

    conf = Settings(gemini_api_key="x", embedding_dimensions=2)
    client = QdrantClient(":memory:")
    qdrant.ensure_collection(client, conf)
    store = qdrant.build_store(client, conf, Fake())
    store.add_documents(list(DOCS.values()))
    return Extras(store, list(DOCS.values()), LINKS)


def ids(documents):
    return [d.metadata["chunk_id"] for d in documents]


def test_the_penalty_comes_with_the_ban_nearest_first_and_within_limits(extras):
    added = extras("what penalty applies", [DOCS["act_2025:186"]])
    assert ids(added)[0] == "act_2025:451"
    assert len(added) == MOST and "act_2025:900" not in ids(added)


def test_nothing_already_found_is_added_again(extras):
    assert extras("penalty", [DOCS["act_2025:186"], *(DOCS[f"act_2025:{n}"] for n in (451, 160, 161, 162))]) == []


def test_a_named_section_is_added_with_its_nearest_part(extras):
    assert ids(extras("home loan interest", [])) == ["act_2025:22:(2)"]
    assert extras("home loan interest", [DOCS["act_2025:22:(1)"]]) == []


def test_names_that_only_show_wording_add_nothing():
    assert records_named("How much TDS is cut on my FD?") == []
    assert records_named("home loan in the new regime") == ["act_2025:202", "act_2025:22"]


def test_the_model_sees_extras_after_every_search_result(extras):
    seen = []

    def write(prompt):
        seen.append(prompt.to_string())
        return {"parsed": Draft(status="not_covered", claims=[])}

    Pipeline(RunnableLambda(lambda _q: [DOCS["act_2025:186"]]), RunnableLambda(write), None,
             "fake", 100, extras).answer("penalty")
    assert "[1] cash receipts" in seen[0] and "[2] penalty for section 186" in seen[0]


def test_a_question_is_embedded_once():
    class Counting(Fake):
        calls = 0

        def embed_query(self, text):
            self.calls += 1
            return super().embed_query(text)

    inner = Counting()
    paced = PacedEmbeddings(inner, Settings(gemini_api_key="x"))
    assert paced.embed_query("penalty") == paced.embed_query("penalty") and inner.calls == 1


def test_a_named_part_of_a_long_section_is_added_itself(extras):
    part = doc("act_2025:2:(22)", "capital asset")
    extras.chunks["act_2025:2"] = [doc("act_2025:2:(5)", "agricultural income"), part]
    assert ids(extras("selling farmland", [])) == ["act_2025:2:(22)"]
    assert extras("selling farmland", [part]) == []
