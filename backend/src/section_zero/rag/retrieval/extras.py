"""Adds the few provisions search misses but the law itself points to.

"What if I take 3 lakh in cash?" finds section 186, the ban, but not section 451, its
penalty, which is headed "...provisions of section 186". These chunks go after the
search results, in space of their own, so they never push one out.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Sequence

from langchain_core.documents import Document

from section_zero.rag.generation.names import parts_named, records_named
from section_zero.rag.retrieval.linked import covers
from section_zero.rag.retrieval.old_sections import Found, parent_id

# Chosen on the training questions. More results, more space and links in the body
# text were tried and found no more answers for the space they took.
SEEDS = 5
MOST = 3
ROOM = 1000  # tokens
PER_OLD = 2  # chunks added for one old number; section 11 became 20 sections


class Extras:
    """Finds linked and named provisions, nearest in meaning to the question first."""

    def __init__(self, store: Any, documents: Sequence[Document], links: list[dict],
                 old: Any = None) -> None:
        self.store, self.old = store, old
        self.chunks: dict[str, list[Document]] = defaultdict(list)
        for document in documents:
            self.chunks[document.metadata["parent_id"]].append(document)
        self.links: dict[str, list[dict]] = defaultdict(list)
        for link in links:
            self.links[link["from"]].append(link)
            self.links[link["to"]].append(link)

    def _linked(self, results: Sequence[Document]) -> list[Document]:
        """Every chunk at the other end of a heading link from the first results."""
        found = []
        for seed in results[:SEEDS]:
            here = seed.metadata["parent_id"]
            for link in self.links.get(here, []):
                if link["from"] == here:
                    there = self.chunks.get(link["to"], [])
                    found += [d for d in there if covers(d.metadata, link)] or there
                elif covers(seed.metadata, link):
                    found += self.chunks.get(link["from"], [])
        return found

    def _place(self, new: str, row: str) -> list[Document]:
        """The chunks of a new section, or only those holding the table row."""
        chunks = self.chunks.get(parent_id(new), [])
        if not row:
            return chunks
        exact = [d for d in chunks if str(d.metadata.get("row")) == row]
        return exact or [d for d in chunks if re.search(
            rf"(?m)^\s*{row}\.?(?:\s|$)", d.metadata["text"])] or chunks

    def _renumbered(self, question: str, found: Found) -> list[Document]:
        """The nearest chunk of each place an old section went, nearest places first,
        then one of the 2025 Act's own section with that number."""
        best = [chunk for new, row in found.places
                for chunk in self._by_nearness(question, self._place(new, row))[:1]]
        own = self.chunks.get(f"act_2025:{found.also_new}", []) if found.also_new else []
        return [*self._by_nearness(question, best)[:PER_OLD], *self._by_nearness(question, own)[:1]]

    def _by_nearness(self, question: str, chunks: list[Document]) -> list[Document]:
        from qdrant_client import models

        ids = {d.metadata["chunk_id"]: d for d in chunks}
        if len(ids) < 2:
            return list(ids.values())
        only = models.Filter(must=[models.FieldCondition(
            key="metadata.chunk_id", match=models.MatchAny(any=list(ids)))])
        near = self.store.similarity_search(question, k=len(ids), filter=only)
        return [ids[d.metadata["chunk_id"]] for d in near]

    def __call__(self, question: str, results: Sequence[Document]) -> list[Document]:
        """The chunks to add after `results`: old section numbers first,
        then named provisions, then linked ones."""
        have = {d.metadata["chunk_id"] for d in results}
        parents = {d.metadata["parent_id"] for d in results}
        wanted = [chunk for found in (self.old.find(question) if self.old else [])
                  for chunk in self._renumbered(question, found)
                  if chunk.metadata["chunk_id"] not in have]
        for part in parts_named(question):
            wanted += [d for d in self.chunks.get(part.rsplit(":", 1)[0], [])
                       if d.metadata["chunk_id"] == part and part not in have]
        for record in records_named(question):
            if record not in parents:
                wanted += self._by_nearness(question, self.chunks.get(record, []))[:1]
        linked = [d for d in self._linked(results) if d.metadata["chunk_id"] not in have]
        wanted += self._by_nearness(question, linked)
        added, used = [], 0
        for chunk in wanted:
            tokens = int(chunk.metadata.get("n_tokens") or 0)
            if chunk not in added and len(added) < MOST and used + tokens <= ROOM:
                added.append(chunk)
                used += tokens
        return added
