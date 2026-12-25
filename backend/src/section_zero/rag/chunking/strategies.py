"""The splitting strategies, in the order the router tries them.

Each strategy turns one parsed record into a list of ``Piece`` -- a body of text
plus where it sits inside the unit. The router turns pieces into Chunks (ids,
headers, metadata); strategies only decide *where to cut*.

Two rules shape everything here:

* **Cut on the draftsman's own structure, not on a character count.** A
  sub-section is a self-contained proposition; half of one is a liability in a
  system that cites law.
* **A fragment must carry its lead-in.** "(1) In this Act, unless the context
  otherwise requires,—" governs every definition under it, so a chunk holding
  definitions (35) to (38) repeats that line. This replaces token overlap: the
  repeated text is the sentence that makes the fragment legible, chosen by
  structure rather than by a sliding window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import (
    CLAUSE,
    DEFINITION,
    FALLBACK,
    SUBSECTION,
    TokenCounter,
    WHOLE,
)

# "(1)", "(12A)" at the start of a line -- a sub-section.
SUBSECTION_MARKER = re.compile(r"^\((\d+[A-Z]?)\)\s*")
# "(a)", "(aa)" -- a clause.
CLAUSE_MARKER = re.compile(r"^\(([a-z]{1,3})\)\s*")
# A definition item: a numbered or lettered item whose text opens with a quote.
DEFINITION_OPENER = re.compile(r'^\s*["\u201c]')
DEFINED_TERM = re.compile(r'^\s*["\u201c]([^"\u201d]+)["\u201d]')
# The unit's own number at the head of its first line: "206. ", "94 . ", "[12A. ".
UNIT_PREFIX = re.compile(r"^\[?\d+[A-Z]*\s*\.\s*")
# A lead-in sentence introducing a list ends with an em-dash or a colon.
LEAD_IN_END = re.compile(r"[—–:-]\s*$")

# A lead-in is repeated into every chunk of a list, so it must be a *sentence*.
# "Everything before the first item" is not always one: rule 158 sub-rule (7)
# puts two whole tables there, 1,437 tokens against a ~670-token budget, and
# repeating that in front of each of its 46 clauses inflated the rule 15.9x.
# Anything over this share of the budget is treated as content, not as an
# introduction, and becomes its own chunk instead of being stamped on siblings.
LEAD_IN_MAX_SHARE = 0.25


@dataclass
class Piece:
    text: str
    chunk_type: str
    trail: str = ""              # breadcrumb tail, e.g. '(1)' or '(35) "demerger"'
    subsection_path: str = ""
    defined_term: str = ""


def strip_unit_prefix(text: str) -> str:
    """Drop the leading '206. ' so the first sub-section marker starts a line.

    Sections open as "206. (1)(a) Irrespective of..."; without this the first
    sub-section would be invisible to the line-anchored markers below and would
    be mistaken for a lead-in.
    """
    lines = text.split("\n")
    if lines:
        lines[0] = UNIT_PREFIX.sub("", lines[0], count=1)
    return "\n".join(lines)


def parse_blocks(text: str, marker: re.Pattern[str]) -> tuple[str, list[tuple[str, str]]]:
    """Split text into (lead-in, [(label, body), ...]) at line-start markers."""
    lead: list[str] = []
    blocks: list[list[str]] = []
    for line in text.split("\n"):
        m = marker.match(line)
        if m:
            blocks.append([m.group(1), line[m.end():]])
        elif blocks:
            blocks[-1][1] += "\n" + line
        else:
            lead.append(line)
    return "\n".join(lead).strip(), [(b[0], b[1].strip()) for b in blocks]


def looks_like_definitions(blocks: list[tuple[str, str]]) -> bool:
    """A definitions list: most items open with a quoted term."""
    if len(blocks) < 3:
        return False
    quoted = sum(1 for _, body in blocks if DEFINITION_OPENER.match(body))
    return quoted >= max(3, int(0.6 * len(blocks)))


def _with_lead(lead: str, body: str) -> str:
    return f"{lead}\n{body}" if lead else body


def lead_in_budget(budget: int, share: float = LEAD_IN_MAX_SHARE) -> int:
    return max(16, int(budget * share))


def is_lead_in(text: str, budget: int, count: TokenCounter) -> bool:
    """A lead-in introduces the list below it (ends with a dash or colon) and is
    short enough to repeat in every chunk of that list."""
    return bool(text) and bool(LEAD_IN_END.search(text)) and count(text) <= lead_in_budget(budget)


def _split_lead(
    lead: str, inner: str, budget: int, count: TokenCounter
) -> tuple[str, str]:
    """Split introductory text into (repeated, standalone).

    ``repeated`` is prepended to every chunk of the list; ``standalone`` is text
    that only looked like an introduction and must stand as its own chunk.
    """
    combined = "\n".join(part for part in (lead, inner) if part).strip()
    if is_lead_in(combined, budget, count):
        return combined, ""
    if is_lead_in(lead, budget, count):
        return lead, inner.strip()
    return "", combined


def _fits(text: str, budget: int, count: TokenCounter) -> bool:
    return count(text) <= budget


def split_definitions(
    lead: str, blocks: list[tuple[str, str]], budget: int, count: TokenCounter
) -> list[Piece]:
    """One chunk per defined term, each repeating the list's lead-in.

    A term whose definition is itself over budget is split further by clause.
    """
    pieces: list[Piece] = []
    for label, body in blocks:
        term_match = DEFINED_TERM.match(body)
        term = term_match.group(1) if term_match else ""
        trail = f"({label}) \"{term}\"" if term else f"({label})"
        text = _with_lead(lead, f"({label}) {body}")
        if _fits(text, budget, count):
            pieces.append(
                Piece(text, DEFINITION, trail, subsection_path=f"({label})", defined_term=term)
            )
            continue
        for i, part in enumerate(
            split_clauses(lead, f"({label}) {body}", budget, count), start=1
        ):
            pieces.append(
                Piece(
                    part.text,
                    DEFINITION,
                    f"{trail} [{i}]",
                    subsection_path=f"({label})",
                    defined_term=term,
                )
            )
    return pieces


def split_clauses(lead: str, body: str, budget: int, count: TokenCounter) -> list[Piece]:
    """Split an oversized block at its clauses '(a)', '(b)'; then fall back."""
    inner_lead, clauses = parse_blocks(body, CLAUSE_MARKER)
    if not clauses:
        return [
            Piece(t, FALLBACK) for t in fallback_split(_with_lead(lead, body), budget, count)
        ]

    repeated_lead, standalone = _split_lead(lead, inner_lead, budget, count)

    pieces: list[Piece] = []
    # Text that only looked like an introduction goes in once, as its own chunk.
    if standalone:
        if _fits(standalone, budget, count):
            pieces.append(Piece(standalone, CLAUSE))
        else:
            pieces.extend(
                Piece(part, FALLBACK) for part in fallback_split(standalone, budget, count)
            )

    for group in _group_to_budget(
        [(f"({label})", f"({label}) {text}") for label, text in clauses],
        repeated_lead,
        budget,
        count,
    ):
        labels, text = group
        if _fits(text, budget, count):
            # A clean cut on the draftsman's own clause boundaries.
            pieces.append(Piece(text, CLAUSE, trail=_range_label(labels)))
        else:
            # No structure left to cut on: the recursive splitter decides.
            pieces.extend(
                Piece(t, FALLBACK, trail=_range_label(labels))
                for t in fallback_split(text, budget, count)
            )
    return pieces


def _range_label(labels: list[str]) -> str:
    if not labels:
        return ""
    return labels[0] if len(labels) == 1 else f"{labels[0]}–{labels[-1]}"


def _group_to_budget(
    items: list[tuple[str, str]], lead: str, budget: int, count: TokenCounter
) -> list[tuple[list[str], str]]:
    """Pack consecutive items into groups that fit, each repeating the lead-in.

    An item larger than the budget on its own becomes a group of one, which the
    caller then splits further.
    """
    groups: list[tuple[list[str], str]] = []
    cur_labels: list[str] = []
    cur_bodies: list[str] = []

    def flush() -> None:
        if cur_bodies:
            groups.append((cur_labels.copy(), _with_lead(lead, "\n".join(cur_bodies))))

    for label, body in items:
        candidate = _with_lead(lead, "\n".join(cur_bodies + [body]))
        if cur_bodies and not _fits(candidate, budget, count):
            flush()
            cur_labels, cur_bodies = [label], [body]
        else:
            cur_labels.append(label)
            cur_bodies.append(body)
    flush()
    return groups


def split_subsections(
    record_text: str, budget: int, count: TokenCounter
) -> list[Piece] | None:
    """Group sub-sections '(1)', '(2)' up to the budget.

    Returns None when the unit has no sub-sections, so the router can move on.
    """
    text = strip_unit_prefix(record_text)
    lead, blocks = parse_blocks(text, SUBSECTION_MARKER)
    if not blocks:
        return None

    # A lead-in only counts as one if it introduces the list (ends with a dash
    # or colon) and is short enough to repeat; otherwise it is ordinary opening
    # text or content, and belongs to one chunk alone.
    repeated_lead = lead if is_lead_in(lead, budget, count) else ""
    if lead and not repeated_lead:
        blocks = [("", lead)] + blocks

    if looks_like_definitions(blocks):
        return split_definitions(repeated_lead, blocks, budget, count)

    pieces: list[Piece] = []
    items = [
        (f"({label})" if label else "", f"({label}) {body}" if label else body)
        for label, body in blocks
    ]
    for labels, grouped in _group_to_budget(items, repeated_lead, budget, count):
        trail = _range_label([l for l in labels if l])
        if _fits(grouped, budget, count):
            pieces.append(Piece(grouped, SUBSECTION, trail, subsection_path=trail))
            continue
        # One oversized sub-section: go down a level.
        body = grouped[len(repeated_lead):].strip() if repeated_lead else grouped
        for part in split_clauses(repeated_lead, body, budget, count):
            pieces.append(
                Piece(
                    part.text,
                    part.chunk_type,
                    f"{trail}{part.trail}" if part.trail else trail,
                    subsection_path=trail,
                )
            )
    return pieces


def fallback_split(
    text: str, budget: int, count: TokenCounter, overlap: int = 0
) -> list[str]:
    """Last resort: LangChain's recursive splitter, measured in tokens.

    Separators prefer a bracketed enumerator, then a line, then a clause break,
    then a sentence. Overlap defaults to zero: structural fragments repeat their
    lead-in instead, which keeps each sentence in exactly one chunk and so keeps
    citations exact. The parameter exists so the eval can measure whether
    overlap earns its duplication (see --overlap on build_chunks.py).
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=overlap,
        length_function=count,
        separators=["\n(", "\n", "; ", ". ", " "],
        keep_separator=True,
    )
    return [p.strip() for p in splitter.split_text(text) if p.strip()]


def baseline_split(
    text: str, budget: int, count: TokenCounter, overlap: int = 0
) -> list[Piece]:
    """The control arm: fixed-size recursive splitting, blind to structure.

    No routing, no table rows, no per-definition chunks, no repeated lead-in --
    what you get from RecursiveCharacterTextSplitter alone. This is the thing the
    structural chunker has to beat on retrieval, and it only means anything if it
    is a fair baseline, so it keeps the same token limit and the same separators.
    """
    return [Piece(part, FALLBACK) for part in fallback_split(text, budget, count, overlap)]


def whole_piece(record_text: str) -> list[Piece]:
    return [Piece(record_text.strip(), WHOLE)]
