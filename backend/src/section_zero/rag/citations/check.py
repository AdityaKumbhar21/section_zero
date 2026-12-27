"""Checks each quote against the source it names, and each number against the
cited text.

This proves the words and figures are in the law. It does not prove the statement
follows from them; that is meaning.py's job.
"""

from __future__ import annotations

import re
from typing import Sequence

from langchain_core.documents import Document

from section_zero.rag.citations.figures import unsupported_numbers
from section_zero.rag.citations.regime import REASON as REGIME_REASON, wrong_way_round
from section_zero.rag.generation.names import names_in
from section_zero.schemas.answer import DIRECT_ANSWER_FAILED, Citation, Claim, Draft, Removed

# Shorter quotes ("the assessee") match almost anything, so they prove nothing.
MIN_WORDS = 3
# "(a)" or "(iv)" standing alone: a list label. Not the "(4)" in "36(4)".
LIST_LABEL = re.compile(r"(?<![\w)])\((?:[a-z]{1,5}|\d{1,3})\)(?=\s)", re.I)

# "; or ..." after a list item: the dots stand for the items skipped.
SKIPPED_ITEMS = re.compile(r";\s*(or|and)?\s*(?:\.{3}|\u2026)")

# "or(b)": the model drops the space the law prints before a list label.
JOINED_LABEL = re.compile(r"\b(and|or)(?=\([a-z\d]{1,5}\)\s)", re.I)
# "...; or" at the end of a quote, where the next list item was left off.
TRAILING_JOIN = re.compile(r"[;,]\s*(?:and|or)\s*$", re.I)


def plain(text: str) -> str:
    """Only letters, digits and signs that change meaning, so line breaks, dashes,
    quote marks and list labels do not matter."""
    return " ".join(re.findall(r"[a-z]+|\d+|[%()]", LIST_LABEL.sub(" ", JOINED_LABEL.sub(r"\1 ", text)).lower()))


def is_in(quote: str, source: str) -> bool:
    """Whether the quote is in the source: whole, or as parts in the same order,
    split only at ; : or a dash. That is how a list's opening words join one item."""
    wanted, text = plain(quote), f" {plain(source)} "
    if len(wanted.split()) < MIN_WORDS:
        return False
    if f" {wanted} " in text:
        return True
    quote = TRAILING_JOIN.sub("", quote.replace("--", "\u2014"))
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


def check(draft: Draft, sources: Sequence[Document],
          question: str = "") -> tuple[list[Claim], list[Removed]]:
    """The claims whose every quote and number is really in the text they cite, and
    the claims that failed. A number may also come from the question. If the first
    claim, the direct answer, fails, all go: the rest alone could mislead."""
    kept, removed = [], []
    for claim in draft.claims:
        citations, texts = [], [question, names_in(question)]
        for quote in claim.quotes:
            if not 1 <= quote.source <= len(sources):
                break
            source = sources[quote.source - 1]
            metadata = source.metadata
            if not is_in(quote.quote, source.page_content):
                break
            texts.append(source.page_content)
            citations.append(Citation(
                label=label(metadata), quote=quote.quote,
                chunk_id=metadata["chunk_id"], parent_id=metadata["parent_id"],
                source_url=metadata.get("source_url") or "",
                pdf_pages=metadata.get("pdf_pages") or [],
            ))
        reason = ""
        if not citations or len(citations) < len(claim.quotes):
            reason = "quote not found in the source"
        elif wrong := unsupported_numbers(claim.text, *texts):
            reason = f"number not in the cited text: {', '.join(sorted(wrong))}"
        elif wrong_way_round(claim.text):
            reason = REGIME_REASON
        if reason:
            removed.append(Removed(text=claim.text, quotes=[q.quote for q in claim.quotes],
                                   reason=reason))
        else:
            kept.append(Claim(text=claim.text, citations=citations))
    if removed and removed[0].text == draft.claims[0].text:
        removed += [Removed(text=c.text, quotes=[q.quote for q in c.citations],
                            reason=DIRECT_ANSWER_FAILED) for c in kept]
        kept = []
    return kept, removed
