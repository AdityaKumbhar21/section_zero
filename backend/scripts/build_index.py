#!/usr/bin/env python
"""Embed the chunks and load them into Qdrant.

    uv run python scripts/build_index.py --dry-run     # counts only, nothing sent
    uv run python scripts/build_index.py               # the real build

Re-running is cheap and safe. LangChain's indexing API keeps a small record of
what it has already written, hashes each chunk's text, and then embeds only
what is new or changed, skips what is unchanged, and deletes what has gone.
A run stopped partway resumes from that record.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.embeddings.gemini import build_embeddings  # noqa: E402
from section_zero.rag.retrieval import qdrant  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents, uuid_key  # noqa: E402

# Where the indexing API keeps its notes on what is already written. SQLite,
# so there is no second service to run; it holds hashes, not vectors.
RECORDS_DB = Path("data/index_records.db")

# The free tier allows about this many texts a day: batching does not help,
# since one request is counted per text.
DAILY_CHUNK_LIMIT = 1000


def outstanding(documents, db: Path, *, force: bool = False) -> list:
    """The documents that still need embedding, worked out from the notebook
    without calling the API. Returns all of them if forced or on a first run."""
    import sqlite3

    from section_zero.rag.retrieval.documents import uuid_key

    if force or not db.exists():
        return list(documents)
    with sqlite3.connect(db) as con:
        keys = {r[0] for r in con.execute("SELECT key FROM upsertion_record")}
    return [d for d in documents if uuid_key(d) not in keys]


def parse_args(argv=None):
    """Parse the command line."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--chunks", default=None)
    p.add_argument("--collection", default=None)
    p.add_argument("--qdrant-url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--dimensions", type=int, default=None)
    p.add_argument("--docs", nargs="*", default=None)
    p.add_argument("--batch-size", type=int, default=None,
                   help="chunks per request; default comes from the token budget")
    p.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    p.add_argument("--yes", action="store_true", help="confirm --recreate when it would discard vectors")
    p.add_argument("--force", action="store_true", help="re-embed everything")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def settings_from(args) -> Settings:
    """Settings from .env, with any flag given on the command line winning."""
    base = Settings.from_env()
    changes = {}
    if args.collection:
        changes["collection"] = args.collection
    if args.qdrant_url:
        changes["qdrant_url"] = args.qdrant_url
    if args.model:
        changes["embedding_model"] = args.model
    if args.dimensions:
        changes["embedding_dimensions"] = args.dimensions
    if args.batch_size:
        changes["batch_texts"] = args.batch_size
    if args.chunks:
        changes["chunks_path"] = Path(args.chunks)
    return replace(base, **changes)


def by_record(documents, target: int):
    """Split the work into slices of roughly `target` documents, cutting only
    between records. Cleanup deletes a record's other chunks, so a slice ending
    mid-record would delete chunks this same run had just written."""
    slices, current, seen = [], [], None
    for document in documents:
        parent = document.metadata.get("parent_id")
        if current and parent != seen and len(current) >= target:
            slices.append(current)
            current = []
        current.append(document)
        seen = parent
    if current:
        slices.append(current)
    return slices


def write_slice(part, records, store, *, batch_size: int, force: bool = False) -> dict:
    """Embed and write what is new in one slice, then delete what its records
    no longer contain. Returns LangChain's counts."""
    from langchain_core.indexing import index

    return index(
        part,
        records,
        store,
        batch_size=batch_size,
        # Not "incremental": that cleans up after every batch, deleting (and
        # then re-embedding) the later chunks of any record longer than one.
        cleanup="scoped_full",
        source_id_key="parent_id",
        key_encoder=uuid_key,
        force_update=force,
    )


def human(seconds: float) -> str:
    """Seconds as "45s" or "2.3m", for progress lines."""
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.1f}m"


def main(argv=None) -> int:
    """Embed whatever changed and write it to Qdrant, skipping chunks already
    indexed. Returns 0, or 1 if the point count disagrees with the chunks file."""
    args = parse_args(argv)
    settings = settings_from(args)

    documents = load_documents(settings.chunks_path, docs=args.docs)
    if not documents:
        print(f"no chunks read from {settings.chunks_path}", file=sys.stderr)
        return 1
    pending = outstanding(documents, RECORDS_DB, force=args.force)
    tokens = sum(int(d.metadata.get("n_tokens") or 0) for d in pending)

    print(
        f"config: chunks={settings.chunks_path} n={len(documents)} "
        f"model={settings.embedding_model} dims={settings.embedding_dimensions} "
        f"collection={settings.collection} url={settings.qdrant_url}"
    )
    print(
        f"pacing: {settings.tokens_per_minute:,} tokens/min, "
        f"{settings.batch_texts} chunks/request (~{settings.batch_tokens:,} tokens)"
    )
    print(
        f"to embed: {len(pending)} of {len(documents)} chunks "
        f"({len(documents) - len(pending)} already indexed, skipped), "
        f"{tokens:,} tokens"
    )
    print(f"floor: {tokens / max(1, settings.tokens_per_minute):.0f} minutes at the cap")
    if len(pending) > DAILY_CHUNK_LIMIT:
        print(
            f"note: the free tier allows about {DAILY_CHUNK_LIMIT} chunks a day, "
            f"so this will stop partway and need a second run",
            file=sys.stderr,
        )

    if args.dry_run:
        print("dry run: nothing sent, nothing written")
        return 0

    from langchain_classic.indexes import SQLRecordManager

    client = qdrant.build_client(settings)

    # Dropping a part-built collection throws away vectors already paid for,
    # so --recreate needs --yes once there is anything to lose.
    if args.recreate and client.collection_exists(settings.collection):
        held = client.count(settings.collection, exact=True).count
        if held and not args.yes:
            print(
                f"--recreate would delete {held} vectors already in "
                f"{settings.collection!r}, which cost API quota to make.\n"
                f"Re-running without any flag embeds only what is missing.\n"
                f"To drop them anyway: --recreate --yes",
                file=sys.stderr,
            )
            return 1

    created = qdrant.ensure_collection(client, settings, recreate=args.recreate)
    print(f"collection: {'created' if created else 'already there'}")

    embeddings = build_embeddings(settings)
    store = qdrant.build_store(client, settings, embeddings)

    RECORDS_DB.parent.mkdir(parents=True, exist_ok=True)
    if args.recreate and RECORDS_DB.exists():
        RECORDS_DB.unlink()  # the collection is gone; its notes are stale
    records = SQLRecordManager(
        namespace=f"qdrant/{settings.collection}", db_url=f"sqlite:///{RECORDS_DB}"
    )
    records.create_schema()

    started = time.monotonic()
    totals = {"num_added": 0, "num_updated": 0, "num_skipped": 0, "num_deleted": 0}
    slices = by_record(documents, settings.batch_texts * 4)
    for i, part in enumerate(slices, 1):
        result = write_slice(
            part, records, store, batch_size=settings.batch_texts, force=args.force
        )
        for key in totals:
            totals[key] += result[key]
        written = totals["num_added"] + totals["num_updated"]
        elapsed = time.monotonic() - started
        rate = written / elapsed if elapsed and written else 0
        left = (len(pending) - written) / rate if rate else 0
        print(
            f"  [{i}/{len(slices)}] embedded {written}/{len(pending)}  "
            f"skipped {totals['num_skipped']}  {human(elapsed)} elapsed"
            + (f"  ~{human(left)} left" if rate else ""),
            flush=True,
        )
    elapsed = time.monotonic() - started

    print(
        f"indexed: added {totals['num_added']}  updated {totals['num_updated']}  "
        f"skipped {totals['num_skipped']}  deleted {totals['num_deleted']}"
    )
    refreshed = qdrant.refresh_metadata(client, settings.collection, documents)
    print(f"metadata refreshed without re-embedding: {refreshed}")
    count = client.count(settings.collection, exact=True).count
    print(f"points in {settings.collection}: {count} (expected {len(documents)})")
    print(f"done in {human(elapsed)}")
    if count != len(documents):
        print("MISMATCH: point count does not match the chunks file", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
