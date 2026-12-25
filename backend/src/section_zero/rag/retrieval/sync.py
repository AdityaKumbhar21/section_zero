"""Deciding what to embed, what to skip and what to delete.

This is the payoff of the two hashes on every chunk. The index is brought up
to date by comparing what the chunks file says with what Qdrant already holds:

  hash differs or id is new  -> embed and upsert
  hash matches               -> skip, costs nothing
  id in Qdrant, not in file  -> delete

So a re-index after a parser fix costs only the chunks that actually changed,
and a run that dies halfway through resumes by asking Qdrant what it got to.
No separate copy of the vectors is kept anywhere: Qdrant is the only store.

Nothing here imports qdrant_client, so it is tested as plain logic.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

# Qdrant point ids must be an unsigned integer or a UUID, and our ids are
# strings like "act_2025:2:(35)". uuid5 maps one to the other the same way
# every run, so re-indexing overwrites a chunk instead of duplicating it.
NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

# Not stored in the payload: the vector is the vector, and embed_text is just
# header + text, which we already keep separately.
PAYLOAD_SKIP = frozenset({"embed_text"})


def point_id(chunk_id: str) -> str:
    """The stable Qdrant id for a chunk id."""
    return str(uuid.uuid5(NAMESPACE, chunk_id))


def payload_of(chunk: Mapping[str, object]) -> dict[str, object]:
    """What gets stored alongside the vector."""
    return {k: v for k, v in chunk.items() if k not in PAYLOAD_SKIP}


@dataclass
class SyncPlan:
    """The work a build has to do."""

    to_embed: list[dict] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    to_delete: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(int(c.get("n_tokens") or 0) for c in self.to_embed)

    def summary(self) -> str:
        return (
            f"embed {len(self.to_embed)}  skip {len(self.unchanged)}  "
            f"delete {len(self.to_delete)}  tokens {self.tokens:,}"
        )


def plan_sync(
    chunks: Sequence[Mapping[str, object]],
    stored: Mapping[str, str],
    *,
    force: bool = False,
) -> SyncPlan:
    """Compare the chunks file with what Qdrant holds.

    `stored` maps chunk_id -> content_hash for every point already indexed.
    `force` re-embeds everything, for when the embedding model changes and the
    chunk text has not -- the hashes would otherwise say nothing needs doing.
    """
    plan = SyncPlan()
    seen: set[str] = set()
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "")
        if not chunk_id:
            raise ValueError(f"chunk without a chunk_id: {dict(chunk)!r}")
        if chunk_id in seen:
            raise ValueError(f"duplicate chunk_id in the chunks file: {chunk_id}")
        seen.add(chunk_id)

        current = str(chunk.get("content_hash") or "")
        if not current:
            raise ValueError(f"chunk without a content_hash: {chunk_id}")

        if not force and stored.get(chunk_id) == current:
            plan.unchanged.append(chunk_id)
        else:
            plan.to_embed.append(dict(chunk))

    plan.to_delete = sorted(set(stored) - seen)
    return plan


def read_chunks(path, *, docs: Iterable[str] | None = None) -> list[dict]:
    """Load the chunks file, optionally only some documents."""
    import json
    from pathlib import Path

    wanted = set(docs) if docs else None
    out: list[dict] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if wanted is None or chunk.get("doc") in wanted:
                out.append(chunk)
    return out
