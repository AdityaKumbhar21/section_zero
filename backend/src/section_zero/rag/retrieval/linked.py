"""Search that also brings in the provision completing one it has found.

A rule titled "Limits for the purposes of Schedule III [Table: Sl. No. 11]"
exists to complete that row. If search finds either, this adds the other. Only
links printed in a heading are followed: links in the text were mostly noise.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

# Chosen on the training questions: links are followed from the first SEEDS
# results, and at most MAX_LINKED chunks are added straight after them.
SEEDS = 5
MAX_LINKED = 3


def load_heading_links(path: str | Path) -> list[dict]:
    """The links printed in a heading, from scripts/build_links.py."""
    with Path(path).open(encoding="utf-8") as handle:
        links = [json.loads(line) for line in handle if line.strip()]
    return [link for link in links if link["where"] == "heading" and not link["in_range"]]


def covers(metadata: dict, link: dict) -> bool:
    """Whether this chunk holds the clause or table row the link points to.
    A chunk with no position of its own is the whole provision, so it does."""
    kind = metadata.get("chunk_type")
    if kind == "table_row":
        return not link["rows"] or str(metadata.get("row")) in link["rows"]
    if kind == "table_note":
        return False
    wanted = re.match(r"\((\d+)", link["clauses"])
    held = [int(n) for n in re.findall(r"\((\d+)", metadata.get("subsection_path") or "")]
    return not wanted or not held or min(held) <= int(wanted[1]) <= max(held)


class LinkedRetriever(BaseRetriever):
    """Wraps another search and adds linked chunks after its first few."""

    base: Any
    store: Any       # only used to rank a linked provision's own chunks
    chunks: dict     # parent_id -> its Documents
    links: dict      # parent_id -> [(link, parent_id at the other end)]

    @classmethod
    def build(cls, base, store, documents: Sequence[Document], links: list[dict]):
        """Index the chunks by provision and the links by both of their ends."""
        chunks, ends = defaultdict(list), defaultdict(list)
        for document in documents:
            chunks[document.metadata["parent_id"]].append(document)
        for link in links:
            ends[link["from"]].append((link, link["to"]))
            ends[link["to"]].append((link, link["from"]))
        return cls(base=base, store=store, chunks=dict(chunks), links=dict(ends))

    def _nearest(self, vector, parent: str, allowed: list[Document]) -> tuple[Document, float]:
        """The allowed chunk of one provision closest in meaning to the question."""
        from qdrant_client import models

        ids = {d.metadata["chunk_id"]: d for d in allowed}
        only = models.Filter(must=[
            models.FieldCondition(
                key="metadata.chunk_id", match=models.MatchAny(any=list(ids))
            )
        ])
        found = self.store.similarity_search_with_score_by_vector(vector, k=1, filter=only)
        if not found:
            raise RuntimeError(f"no chunk of {parent} is in the index; rebuild it")
        document, similarity = found[0]
        return ids[document.metadata["chunk_id"]], similarity

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        results = self.base.invoke(query)
        seeds = results[:SEEDS]
        taken = {d.metadata["chunk_id"] for d in seeds}
        vector, added = None, []
        for seed in seeds:
            here = seed.metadata["parent_id"]
            options = []
            for link, there in self.links.get(here, []):
                # The clause named is always in the provision the link points to.
                if link["to"] == here and not covers(seed.metadata, link):
                    continue
                allowed = self.chunks.get(there, [])
                if link["to"] == there:
                    allowed = [d for d in allowed if covers(d.metadata, link)] or allowed
                if not allowed:
                    continue
                vector = vector or self.store.embeddings.embed_query(query)
                options.append(self._nearest(vector, there, allowed))
            options = [o for o in options if o[0].metadata["chunk_id"] not in taken]
            if options and len(added) < MAX_LINKED:
                best = max(options, key=lambda o: o[1])[0]
                taken.add(best.metadata["chunk_id"])
                added.append(best)
        rest = [d for d in results[SEEDS:] if d.metadata["chunk_id"] not in taken]
        return [*seeds, *added, *rest]
