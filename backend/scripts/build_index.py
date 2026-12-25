#!/usr/bin/env python
"""Embed the chunks and load them into Qdrant.

    uv run python scripts/build_index.py --dry-run     # what would happen, no calls
    uv run python scripts/build_index.py --fake        # full run, no API key, no cost
    uv run python scripts/build_index.py               # the real build

Re-running is cheap and safe: every chunk carries a content_hash, so only
chunks whose text changed are embedded again. A run interrupted by a rate
limit resumes from where it stopped, because what it got to is recorded in
Qdrant itself.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.embeddings.base import plan_batches  # noqa: E402
from section_zero.rag.retrieval import qdrant_store  # noqa: E402
from section_zero.rag.retrieval.sync import plan_sync, read_chunks  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chunks", default=None, help="chunks file (default data/chunks/chunks.jsonl)")
    p.add_argument("--collection", default=None, help="Qdrant collection name")
    p.add_argument("--qdrant-url", default=None, help="default http://localhost:6333")
    p.add_argument("--model", default=None, help="embedding model id")
    p.add_argument("--dimensions", type=int, default=None, help="768, 1536 or 3072")
    p.add_argument("--docs", nargs="*", default=None, help="only these documents, e.g. act_2025")
    p.add_argument("--take", type=int, default=0, help="only the first N chunks, for a trial run")
    p.add_argument("--fake", action="store_true", help="use the keyless test embedder")
    p.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    p.add_argument("--force", action="store_true", help="re-embed everything, ignoring hashes")
    p.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    p.add_argument("--batch-texts", type=int, default=None)
    p.add_argument("--batch-tokens", type=int, default=None)
    p.add_argument("--tpm", type=int, default=None, help="tokens per minute cap")
    p.add_argument("--rpm", type=int, default=None, help="requests per minute cap")
    return p.parse_args(argv)


def settings_from(args: argparse.Namespace) -> Settings:
    base = Settings.from_env()
    changes: dict = {}
    if args.collection:
        changes["collection"] = args.collection
    if args.qdrant_url:
        changes["qdrant_url"] = args.qdrant_url
    if args.model:
        changes["embedding_model"] = args.model
    if args.dimensions:
        changes["embedding_dimensions"] = args.dimensions
    if args.batch_texts:
        changes["batch_texts"] = args.batch_texts
    if args.batch_tokens:
        changes["batch_tokens"] = args.batch_tokens
    if args.tpm:
        changes["tokens_per_minute"] = args.tpm
    if args.rpm:
        changes["requests_per_minute"] = args.rpm
    if args.chunks:
        changes["chunks_path"] = Path(args.chunks)
    from dataclasses import replace

    return replace(base, **changes)


def build_embedder(settings: Settings, fake: bool):
    if fake:
        from section_zero.rag.embeddings.fake import FakeEmbedder

        return FakeEmbedder(dimensions=256)
    from section_zero.rag.embeddings.gemini import GeminiEmbedder

    return GeminiEmbedder(settings)


def human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f}m"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = settings_from(args)

    chunks = read_chunks(settings.chunks_path, docs=args.docs)
    if args.take:
        chunks = chunks[: args.take]
    if not chunks:
        print(f"no chunks read from {settings.chunks_path}", file=sys.stderr)
        return 1

    embedder = build_embedder(settings, args.fake)
    dimensions = embedder.dimensions

    print(
        f"config: chunks={settings.chunks_path} n={len(chunks)} "
        f"model={embedder.name} dims={dimensions} "
        f"collection={settings.collection} url={settings.qdrant_url}"
    )
    print(
        f"pacing: {settings.tokens_per_minute:,} tokens/min  "
        f"{settings.requests_per_minute} requests/min  "
        f"batch<={settings.batch_texts} texts / {settings.batch_tokens:,} tokens"
    )

    client = qdrant_store.build_client(settings.qdrant_url, settings.qdrant_api_key)
    created = qdrant_store.ensure_collection(
        client, settings.collection, dimensions, recreate=args.recreate
    )
    print(f"collection: {'created' if created else 'already there'}")

    stored = qdrant_store.stored_hashes(client, settings.collection)
    plan = plan_sync(chunks, stored, force=args.force)
    print(f"plan: {plan.summary()}")

    batches = plan_batches(
        [c.get("embed_text") or c["text"] for c in plan.to_embed],
        [int(c.get("n_tokens") or 1) for c in plan.to_embed],
        max_texts=settings.batch_texts,
        max_tokens=settings.batch_tokens,
    )
    minutes = plan.tokens / max(1, settings.tokens_per_minute)
    print(f"requests: {len(batches)}   estimated time: {human(minutes * 60)}")

    if args.dry_run:
        print("dry run: nothing sent, nothing written")
        return 0

    started = time.monotonic()
    done = 0
    for i, batch in enumerate(batches, 1):
        vectors = embedder.embed_documents(batch.texts, tokens=batch.tokens)
        rows = [plan.to_embed[j] for j in batch.indices]
        qdrant_store.upsert(client, settings.collection, rows, vectors)
        done += len(batch)
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed else 0
        left = (len(plan.to_embed) - done) / rate if rate else 0
        print(
            f"  [{i}/{len(batches)}] {done}/{len(plan.to_embed)} chunks  "
            f"{batch.tokens:,} tokens  {human(elapsed)} elapsed  ~{human(left)} left",
            flush=True,
        )

    removed = qdrant_store.delete(client, settings.collection, plan.to_delete)
    if removed:
        print(f"deleted: {removed} chunks no longer in the chunks file")

    count = client.count(settings.collection, exact=True).count
    expected = len(chunks)
    print(f"indexed: {count} points in {settings.collection} (expected {expected})")
    if count != expected:
        print("MISMATCH: point count does not match the chunks file", file=sys.stderr)
        return 1
    print(f"done in {human(time.monotonic() - started)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
