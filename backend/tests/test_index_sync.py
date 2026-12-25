"""Tests for deciding what to embed, and for the Qdrant write path.

A stub stands in for the Qdrant server, so these run with no container.
"""

from __future__ import annotations

import json

import pytest

from section_zero.rag.retrieval import qdrant_store
from section_zero.rag.retrieval.sync import (
    payload_of,
    plan_sync,
    point_id,
    read_chunks,
)


def chunk(chunk_id: str, content_hash: str, **extra) -> dict:
    base = {
        "chunk_id": chunk_id,
        "content_hash": content_hash,
        "text": "body",
        "embed_text": "header\n\nbody",
        "n_tokens": 10,
        "doc": "act_2025",
    }
    base.update(extra)
    return base


# ------------------------------------------------------------- point ids

def test_a_chunk_id_always_maps_to_the_same_point_id():
    assert point_id("act_2025:2:(35)") == point_id("act_2025:2:(35)")


def test_different_chunks_get_different_point_ids():
    assert point_id("act_2025:2:(35)") != point_id("act_2025:2:(36)")


def test_point_ids_are_uuids_because_qdrant_rejects_our_string_ids():
    import uuid

    uuid.UUID(point_id("rules_2026:158:(7)(a)"))


# ----------------------------------------------------------------- plan

def test_a_new_chunk_is_embedded():
    plan = plan_sync([chunk("a", "h1")], {})
    assert [c["chunk_id"] for c in plan.to_embed] == ["a"]
    assert plan.unchanged == [] and plan.to_delete == []


def test_an_unchanged_chunk_is_skipped():
    plan = plan_sync([chunk("a", "h1")], {"a": "h1"})
    assert plan.to_embed == [] and plan.unchanged == ["a"]


def test_a_changed_chunk_is_re_embedded():
    plan = plan_sync([chunk("a", "h2")], {"a": "h1"})
    assert [c["chunk_id"] for c in plan.to_embed] == ["a"]


def test_a_chunk_that_left_the_file_is_deleted():
    plan = plan_sync([chunk("a", "h1")], {"a": "h1", "gone": "h9"})
    assert plan.to_delete == ["gone"]


def test_force_re_embeds_even_when_nothing_changed():
    """For when the embedding model changes but the text did not."""
    plan = plan_sync([chunk("a", "h1")], {"a": "h1"}, force=True)
    assert len(plan.to_embed) == 1 and plan.unchanged == []


def test_a_half_finished_run_resumes_from_what_qdrant_holds():
    chunks = [chunk(f"c{i}", f"h{i}") for i in range(10)]
    stored = {f"c{i}": f"h{i}" for i in range(6)}  # the run died after six
    plan = plan_sync(chunks, stored)
    assert [c["chunk_id"] for c in plan.to_embed] == ["c6", "c7", "c8", "c9"]
    assert len(plan.unchanged) == 6


def test_the_plan_counts_only_the_tokens_it_will_actually_spend():
    chunks = [chunk("a", "h1", n_tokens=100), chunk("b", "h2", n_tokens=250)]
    assert plan_sync(chunks, {"a": "h1"}).tokens == 250


def test_a_chunk_without_a_hash_is_refused():
    with pytest.raises(ValueError, match="content_hash"):
        plan_sync([chunk("a", "")], {})


def test_a_duplicate_chunk_id_is_refused():
    with pytest.raises(ValueError, match="duplicate"):
        plan_sync([chunk("a", "h1"), chunk("a", "h2")], {})


# -------------------------------------------------------------- payload

def test_the_payload_keeps_the_text_but_drops_the_duplicate_embed_text():
    payload = payload_of(chunk("a", "h1"))
    assert payload["text"] == "body"
    assert "embed_text" not in payload
    assert payload["content_hash"] == "h1"


def test_reading_chunks_can_filter_to_one_document(tmp_path):
    path = tmp_path / "chunks.jsonl"
    rows = [chunk("a", "h1", doc="act_2025"), chunk("b", "h2", doc="rules_2026")]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert len(read_chunks(path)) == 2
    assert [c["chunk_id"] for c in read_chunks(path, docs=["rules_2026"])] == ["b"]


# --------------------------------------------------------- stub Qdrant

class StubQdrant:
    """Enough of the Qdrant client to test our side of the conversation."""

    def __init__(self, exists=False, size=3072):
        self.exists = exists
        self.size = size
        self.points: dict = {}
        self.indexes: list[str] = []
        self.created = False
        self.deleted_collection = False

    def collection_exists(self, name):
        return self.exists

    def create_collection(self, collection_name, vectors_config):
        self.created = True
        self.exists = True
        self.size = vectors_config.size

    def delete_collection(self, name):
        self.deleted_collection = True
        self.exists = False
        self.points.clear()

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.indexes.append(field_name)

    def get_collection(self, name):
        size = self.size
        return type(
            "Info",
            (),
            {"config": type("C", (), {"params": type("P", (), {"vectors": type("V", (), {"size": size})()})()})()},
        )()

    def upsert(self, collection_name, points):
        for p in points:
            self.points[p.id] = p

    def delete(self, collection_name, points_selector):
        for pid in points_selector.points:
            self.points.pop(pid, None)

    def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
        items = sorted(self.points.values(), key=lambda p: str(p.id))
        start = int(offset or 0)
        page = items[start : start + limit]
        nxt = start + limit if start + limit < len(items) else None
        return page, nxt

    def count(self, name, exact=True):
        return type("C", (), {"count": len(self.points)})()


def test_a_missing_collection_is_created_with_the_payload_indexes():
    client = StubQdrant(exists=False)
    assert qdrant_store.ensure_collection(client, "c", 3072) is True
    assert client.size == 3072
    assert set(qdrant_store.INDEXED_FIELDS) <= set(client.indexes)


def test_an_existing_collection_is_reused():
    client = StubQdrant(exists=True, size=3072)
    assert qdrant_store.ensure_collection(client, "c", 3072) is False
    assert client.created is False


def test_a_vector_size_mismatch_is_an_error_not_a_silent_reuse():
    """768-number vectors in a 3072-number collection give nonsense results."""
    client = StubQdrant(exists=True, size=768)
    with pytest.raises(RuntimeError, match="3072-number"):
        qdrant_store.ensure_collection(client, "c", 3072)


def test_recreate_drops_the_old_collection_first():
    client = StubQdrant(exists=True, size=768)
    assert qdrant_store.ensure_collection(client, "c", 3072, recreate=True) is True
    assert client.deleted_collection and client.size == 3072


def test_upsert_then_read_back_the_hashes():
    client = StubQdrant(exists=True)
    rows = [chunk("a", "h1"), chunk("b", "h2")]
    qdrant_store.upsert(client, "c", rows, [[0.1] * 4, [0.2] * 4])
    assert qdrant_store.stored_hashes(client, "c") == {"a": "h1", "b": "h2"}


def test_upserting_the_same_chunk_twice_overwrites_instead_of_duplicating():
    client = StubQdrant(exists=True)
    qdrant_store.upsert(client, "c", [chunk("a", "h1")], [[0.1] * 4])
    qdrant_store.upsert(client, "c", [chunk("a", "h2")], [[0.9] * 4])
    assert client.count("c").count == 1
    assert qdrant_store.stored_hashes(client, "c") == {"a": "h2"}


def test_a_vector_count_mismatch_is_refused_before_writing():
    client = StubQdrant(exists=True)
    with pytest.raises(ValueError, match="2 chunks but 1 vectors"):
        qdrant_store.upsert(client, "c", [chunk("a", "h1"), chunk("b", "h2")], [[0.1] * 4])


def test_delete_removes_the_named_chunks():
    client = StubQdrant(exists=True)
    qdrant_store.upsert(client, "c", [chunk("a", "h1"), chunk("b", "h2")], [[0.1] * 4] * 2)
    assert qdrant_store.delete(client, "c", ["a"]) == 1
    assert qdrant_store.stored_hashes(client, "c") == {"b": "h2"}


def test_reading_hashes_pages_through_everything():
    client = StubQdrant(exists=True)
    rows = [chunk(f"c{i:04d}", f"h{i}") for i in range(1200)]
    qdrant_store.upsert(client, "c", rows, [[0.1] * 4] * 1200)
    assert len(qdrant_store.stored_hashes(client, "c")) == 1200


def test_reading_hashes_from_a_missing_collection_is_empty_not_an_error():
    assert qdrant_store.stored_hashes(StubQdrant(exists=False), "c") == {}


# ------------------------------------------------------------- citations

@pytest.mark.parametrize(
    "kind,number,path,expected",
    [
        ("section", "67", "(1)", "Section 67(1)"),
        ("section", "2", "(35)", "Section 2(35)"),
        ("rule", "158", "(7)(a)", "Rule 158(7)(a)"),
        ("schedule", "Schedule III", "", "Schedule III"),
        ("appendix", "Appendix II", "(1)", "Appendix II(1)"),
    ],
)
def test_a_hit_cites_itself_without_repeating_the_word(kind, number, path, expected):
    hit = qdrant_store.Hit(
        chunk_id="x",
        score=1.0,
        payload={"kind": kind, "number": number, "subsection_path": path},
    )
    assert hit.citation == expected
