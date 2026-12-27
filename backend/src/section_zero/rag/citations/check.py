"""Checks each quote the model gives against the source it names.

This proves the quoted words are in the law. It does not prove the statement
follows from them; that is meaning.py's job.
"""

from __future__ import annotations

import re
from typing import Sequence

from langchain_core.documents import Document

from section_zero.schemas.answer import Citation, Claim, Draft, Removed

# Shorter quotes ("the assessee") match almost anything, so they prove nothing.
MIN_WORDS = 3
# "(a)" or "(iv)" standing alone: a list label. Not the "(4)" in "36(4)".
LIST_LABEL = re.compile(r"(?<![\w)])\((?:[a-z]{1,5}|\d{1,3})\)(?=\s)", re.I)

# "; or ..." after a list item: the dots stand for the items skipped.
SKIPPED_ITEMS = re.compile(r";\s*(or|and)?\s*(?:\.{3}|\u2026)")


def plain(text: str) -> str:
    """Only letters, digits and signs that change meaning, so line breaks, dashes,
    quote marks and list labels do not matter."""
    return " ".join(re.findall(r"[a-z]+|\d+|[%()]", LIST_LABEL.sub(" ", text).lower()))


def is_in(quote: str, source: str) -> bool:
    """Whether the quote is in the source: whole, or as parts in the same order,
    split only at ; : or a dash. That is how a list's opening words join one item."""
    wanted, text = plain(quote), f" {plain(source)} "
    if len(wanted.split()) < MIN_WORDS:
        return False
    if f" {wanted} " in text:
        return True
    quote = SKIPPED_ITEMS.sub(lambda m: f" {m[1] or ''}; ", quote)
    start = 0
    for part in filter(None, map(plain, re.split(r"[;:\u2014]", quote))):
        found = text.find(f" {part} ", start)
        if found < 0 or len(part.split()) < MIN_WORDS:
            return False
        start = found + len(part) + 1
    return True


def label(metadata: dict) -> str:
    """A readable reference, e.g. "Section 22(1), Income-tax Act, 2025"."""
    number, kind = str(metadata["number"]), str(metadata["kind"])
    name = number if number.lower().startswith(kind) else f"{kind.capitalize()} {number}"
    if metadata.get("row"):
        name += f", Sl. No. {metadata['row']}"
    else:
        name += str(metadata.get("subsection_path") or "")
    return f"{name}, {metadata['doc_label']}"


def check(draft: Draft, sources: Sequence[Document]) -> tuple[list[Claim], list[Removed]]:
    """The claims whose every quote is really in its source, and the claims that
    failed, with their quotes. One bad quote fails its claim."""
    kept, removed = [], []
    for claim in draft.claims:
        citations = []
        for quote in claim.quotes:
            if not 1 <= quote.source <= len(sources):
                break
            source = sources[quote.source - 1]
            metadata = source.metadata
            if not is_in(quote.quote, source.page_content):
                break
            citations.append(Citation(
                label=label(metadata), quote=quote.quote,
                chunk_id=metadata["chunk_id"], parent_id=metadata["parent_id"],
                source_url=metadata.get("source_url") or "",
                pdf_pages=metadata.get("pdf_pages") or [],
            ))
        if citations and len(citations) == len(claim.quotes):
            kept.append(Claim(text=claim.text, citations=citations))
        else:
            removed.append(Removed(text=claim.text, quotes=[q.quote for q in claim.quotes],
                                   reason="quote not found in the source"))
    return kept, removed
