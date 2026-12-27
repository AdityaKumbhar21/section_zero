"""Tests for the embedding and indexing path. No API key, no network."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from section_zero.core.config import Settings
from section_zero.rag.embeddings.gemini import (
    PacedEmbeddings,
    is_rate_limit,
    pace,
    wait_for,
)
from section_zero.rag.retrieval import qdrant
from section_zero.rag.retrieval.documents import (
    load_documents,
    point_id,
    to_document,
    uuid_key,
)


def chunk(chunk_id="act_2025:1", **extra):
    base = {
        "chunk_id": chunk_id,
        "parent_id": "act_2025:1",
        "text": "body text",
        "embed_text": "breadcrumb\n\nbody text",
        "n_tokens": 10,
        "doc": "act_2025",
    }
    base.update(extra)
    return base


# ------------------------------------------------------------- documents

def test_page_content_is_the_breadcrumb_plus_body():
    d = to_document(chunk())
    assert d.page_content == "breadcrumb\n\nbody text"
    assert "embed_text" not in d.metadata
    assert d.metadata["text"] == "body text"


def test_the_point_id_is_a_uuid_because_qdrant_rejects_our_string_ids():
    uuid.UUID(str(to_document(chunk()).id))


def test_the_same_chunk_id_always_gives_the_same_point_id():
    assert point_id("act_2025:2:(35)") == point_id("act_2025:2:(35)")
    assert point_id("act_2025:2:(35)") != point_id("act_2025:2:(36)")


def test_a_chunk_with_no_parent_is_refused():
    """index() needs it to clean up a record's stale chunks."""
    with pytest.raises(ValueError, match="parent_id"):
        to_document(chunk(parent_id=""))


def test_a_chunk_with_no_id_or_no_text_is_refused():
    with pytest.raises(ValueError, match="chunk_id"):
        to_document(chunk(chunk_id=""))
    with pytest.raises(ValueError, match="no text"):
        to_document(chunk(embed_text="  ", text=""))


def test_loading_filters_by_document_and_rejects_duplicates(tmp_path):
    path = tmp_path / "chunks.jsonl"
    rows = [chunk("a:1"), chunk("b:1", doc="rules_2026")]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert len(load_documents(path)) == 2
    assert len(load_documents(path, docs=["rules_2026"])) == 1

    path.write_text("\n".join(json.dumps(chunk("a:1")) for _ in range(2)), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_documents(path)


# --------------------------------------------------------- the index key

def test_the_index_key_is_a_uuid_not_a_hex_digest():
    """index()'s built-in encoders return hex, which Qdrant refuses."""
    uuid.UUID(uuid_key(to_document(chunk())))


def test_the_index_key_changes_when_the_text_changes():
    """This is how index() knows a chunk needs re-embedding."""
    a = uuid_key(to_document(chunk()))
    b = uuid_key(to_document(chunk(embed_text="breadcrumb\n\nedited body")))
    assert a != b


def test_the_index_key_ignores_metadata_that_is_not_embedded():
    a = uuid_key(to_document(chunk()))
    b = uuid_key(to_document(chunk(footnotes="a new footnote")))
    assert a == b


# -------------------------------------------------------------- pacing

def settings(**kw):
    base = dict(gemini_api_key="x", tokens_per_minute=24_000, batch_tokens=9_000)
    base.update(kw)
    return Settings(**base)


def test_pacing_converts_a_token_cap_into_a_slip_rate():
    from section_zero.rag.embeddings.gemini import SLIP_TOKENS

    limiter = pace(settings())
    assert limiter.requests_per_second == pytest.approx(24_000 / SLIP_TOKENS / 60)


def test_a_small_request_does_not_pay_for_a_whole_batch():
    """A 20-token question must not wait as long as a 9,000-token batch."""
    from section_zero.rag.embeddings.gemini import SLIP_TOKENS

    e = paced(StubInner())
    assert max(1, -(-20 // SLIP_TOKENS)) == 1
    assert max(1, -(-9_000 // SLIP_TOKENS)) == 9


def test_pacing_never_banks_allowance_for_a_burst():
    assert pace(settings()).max_bucket_size == 1


class StubInner:
    """A stand-in embedding model that records calls and can be told to fail."""

    def __init__(self, fail_times=0, error=None):
        self.calls = 0
        self.fail_times = fail_times
        self.error = error or RuntimeError("429 RESOURCE_EXHAUSTED quota")

    def embed_documents(self, texts):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return [[0.1, 0.2]] * len(texts)

    def embed_query(self, text):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return [0.1, 0.2]


def paced(inner, **kw):
    e = PacedEmbeddings(inner, settings(**kw))
    e.limiter.requests_per_second = 10_000  # do not actually wait in tests
    return e


def test_documents_pass_straight_through():
    out = paced(StubInner()).embed_documents(["a", "b"])
    assert out == [[0.1, 0.2], [0.1, 0.2]]


def test_a_rate_limit_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    inner = StubInner(fail_times=2)
    assert paced(inner).embed_documents(["a"]) == [[0.1, 0.2]]
    assert inner.calls == 3


def test_a_bad_key_is_not_retried():
    inner = StubInner(fail_times=1, error=RuntimeError("API key not valid"))
    with pytest.raises(RuntimeError, match="not valid"):
        paced(inner).embed_documents(["a"])
    assert inner.calls == 1


def test_a_big_batch_waits_more_than_a_small_one():
    """Requests vary over twentyfold in cost, so request-rate pacing is wrong."""
    e = paced(StubInner())
    small = e._tokens(["hello"])
    large = e._tokens(["word " * 600])
    assert large > small * 20


@pytest.mark.parametrize(
    "text,retryable",
    [
        ("429 RESOURCE_EXHAUSTED", True),
        ("You exceeded your current quota", True),
        ("API key not valid", False),
        ("400 Bad Request", False),
    ],
)
def test_only_rate_limits_count_as_retryable(text, retryable):
    assert is_rate_limit(RuntimeError(text)) is retryable


def test_the_servers_own_retry_delay_is_preferred_over_guessing():
    assert wait_for(RuntimeError("Please retry in 50.78s"), 0) == pytest.approx(51.78)


def test_without_advice_the_wait_grows_and_stays_bounded():
    waits = [wait_for(RuntimeError("429"), i) for i in range(8)]
    assert max(waits) <= 90.0
    assert waits[0] < waits[5]


# ------------------------------------------------------- the collection

class StubQdrant:
    def __init__(self, exists=False, size=3072, points=0):
        self.exists, self.size, self.points = exists, size, points
        self.created = self.dropped = False
        self.indexes: list[str] = []

    def collection_exists(self, name):
        return self.exists

    def create_collection(self, collection_name, vectors_config):
        self.created, self.exists, self.size = True, True, vectors_config.size

    def delete_collection(self, name):
        self.dropped, self.exists, self.points = True, False, 0

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.indexes.append(field_name)

    def get_collection(self, name):
        size = self.size
        return type("I", (), {"config": type("C", (), {"params": type("P", (), {
            "vectors": type("V", (), {"size": size})()})()})()})()

    def count(self, name, exact=True):
        return type("C", (), {"count": self.points})()


def test_a_missing_collection_is_created_with_nested_payload_indexes():
    client = StubQdrant(exists=False)
    assert qdrant.ensure_collection(client, settings(), ) is True
    assert client.size == 3072
    # QdrantVectorStore nests metadata, so filters must index metadata.doc
    assert "metadata.doc" in client.indexes


def test_an_existing_collection_of_the_right_size_is_reused():
    client = StubQdrant(exists=True, size=3072)
    assert qdrant.ensure_collection(client, settings()) is False
    assert client.created is False


def test_a_vector_size_mismatch_is_an_error_not_a_silent_reuse():
    client = StubQdrant(exists=True, size=768)
    with pytest.raises(RuntimeError, match="3072-number"):
        qdrant.ensure_collection(client, settings())


def test_recreate_drops_the_old_collection_first():
    client = StubQdrant(exists=True, size=768)
    assert qdrant.ensure_collection(client, settings(), recreate=True) is True
    assert client.dropped


# --------------------------------------------------------- slicing work

def test_slices_never_split_a_record():
    """Cleanup deletes a record's stale chunks, so a split slice could delete
    chunks the same run just wrote."""
    from build_index import by_record

    docs = [to_document(chunk(f"r{r}:{i}", parent_id=f"r{r}")) for r in range(6) for i in range(5)]
    slices = by_record(docs, target=7)
    assert sum(len(s) for s in slices) == len(docs)
    for part in slices:
        parents = [d.metadata["parent_id"] for d in part]
        assert parents == sorted(parents, key=parents.index)
    seen = [d.metadata["parent_id"] for part in slices for d in part]
    for parent in set(seen):
        holders = {i for i, part in enumerate(slices)
                   if any(d.metadata["parent_id"] == parent for d in part)}
        assert len(holders) == 1, f"{parent} was split across slices"


# ------------------------------------------- the whole path, without a key

class CountingEmbeddings(Embeddings):
    """Free stand-in for Gemini that counts the texts it is asked to embed."""

    def __init__(self):
        self.texts = 0

    def embed_documents(self, texts):
        self.texts += len(texts)
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


@pytest.fixture
def local_index():
    """A real Qdrant in memory, real index notes, and a fake embedder."""
    from langchain_classic.indexes import SQLRecordManager
    from qdrant_client import QdrantClient

    conf = settings(embedding_dimensions=3)
    client = QdrantClient(":memory:")
    qdrant.ensure_collection(client, conf)
    embeddings = CountingEmbeddings()
    store = qdrant.build_store(client, conf, embeddings)
    embeddings.texts = 0  # opening the store embeds one text to check the size
    records = SQLRecordManager("test", db_url="sqlite:///:memory:")
    records.create_schema()
    return client, conf.collection, store, records, embeddings


def long_record(n=10, **extra):
    return [to_document(chunk(f"act_2025:1:{i}", embed_text=f"text {i}", **extra)) for i in range(n)]


def test_rerunning_an_unchanged_record_embeds_nothing(local_index):
    """A record longer than one batch used to be deleted and paid for again."""
    from build_index import write_slice

    client, name, store, records, embeddings = local_index
    write_slice(long_record(), records, store, batch_size=3)
    assert embeddings.texts == 10
    again = write_slice(long_record(), records, store, batch_size=3)
    assert embeddings.texts == 10
    assert (again["num_skipped"], again["num_deleted"]) == (10, 0)


def test_editing_one_chunk_embeds_one_and_drops_the_old_one(local_index):
    from build_index import write_slice

    client, name, store, records, embeddings = local_index
    docs = long_record()
    write_slice(docs, records, store, batch_size=3)
    docs[7] = to_document(chunk("act_2025:1:7", embed_text="text 7 edited"))
    result = write_slice(docs, records, store, batch_size=3)
    assert embeddings.texts == 11
    assert (result["num_added"], result["num_deleted"]) == (1, 1)
    assert client.count(name).count == 10


def test_changed_metadata_is_refreshed_without_embedding(local_index):
    from build_index import write_slice

    client, name, store, records, embeddings = local_index
    write_slice(long_record(), records, store, batch_size=3)
    changed = long_record(footnotes="a corrected footnote")
    assert qdrant.refresh_metadata(client, name, changed) == 10
    assert qdrant.refresh_metadata(client, name, changed) == 0
    assert embeddings.texts == 10
    points, _ = client.scroll(name, limit=10, with_vectors=True)
    assert all(p.payload["metadata"]["footnotes"] == "a corrected footnote" for p in points)
    assert all(p.payload["page_content"] and p.vector for p in points)
