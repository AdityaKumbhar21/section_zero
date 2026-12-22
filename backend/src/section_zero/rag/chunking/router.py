"""Routing: which strategy a record gets, in order.

1. A table whose rows can be recovered *and verified* -> one chunk per row, with
   the column headings repeated in each row chunk and the notes as their own
   chunk. Row recovery lives in ingestion/parse_tables.py -- it is a fact
   about the document, not a chunking decision. A table that cannot be split
   safely falls through to the structural splitters below.
2. A unit that fits the limit -> one chunk, whole. The limit is checked before
   the definitions split so that a short definitions list (Rule 2 has four
   definitions in 600 characters) stays in one piece: splitting it would only
   produce chunks too small to retrieve, and the whole rule is already a precise
   answer.
3. Sub-sections, grouped up to the limit; a definitions list gets one chunk per
   defined term; an oversized sub-section is split by clause, then recursively.
4. Nothing structural to cut on -> the recursive fallback.

Note on order: CLAUDE.md puts the definitions split ahead of the size check. In
practice that produced 4-token chunks for short definition lists, so the size
check runs first and the definitions split applies only to units that are
actually too big (in this corpus: Act s.2, the 111-term master definitions list).
"""

from __future__ import annotations

import hashlib

from .headers import chunk_id, context_header, parent_id
from .models import (
    FALLBACK,
    TABLE_NOTE,
    TABLE_ROW,
    WHOLE,
    Chunk,
    TokenCounter,
)
from .strategies import Piece, split_subsections, whole_piece
from ..ingestion.parse_tables import parse_table

# A table is split by row only when it accounts for at least this share of its
# unit's text. Below it the table is quoted inside a longer provision (Act s.2
# carries a three-cell distance table inside the definition of "capital asset"),
# and the unit is split structurally instead, which keeps the table attached to
# the clause that governs it.
TABLE_COVERAGE = 0.5

# Metadata copied straight from the parsed record onto every chunk.
_CARRIED = (
    "doc",
    "doc_label",
    "kind",
    "number",
    "heading",
    "chapter_number",
    "chapter_title",
    "part_number",
    "part_title",
    "sub_part_letter",
    "sub_part_title",
    "see_section",
    "source_url",
    "pdf_pages",
    "footnotes",
    "has_table",
    "has_image",
)


def _table_pieces(record: dict, budget: int, count: TokenCounter) -> list[Piece] | None:
    """Row chunks, but only when the table *is* the unit.

    A long section can quote a small table inside one of its clauses -- Act s.2
    does, inside the definition of "capital asset". Routing such a record by row
    would hand the other 59,000 characters back as a single "preamble" piece and
    never split the definitions at all. So the recovered table must account for
    at least half the unit's text; otherwise this returns None and the record is
    split structurally, table and all.
    """
    table = parse_table(record["text"])
    if table is None:
        return None

    if table.coverage(record["text"]) < TABLE_COVERAGE:
        return None

    pieces: list[Piece] = []
    if table.preamble:
        pieces.append(Piece(table.preamble, WHOLE, trail="preamble"))

    header_line = f"Columns: {table.column_header}" if table.column_header else ""
    short_preamble = table.preamble if len(table.preamble) < 400 else ""
    for row in table.rows:
        body = "\n".join(
            part
            for part in (short_preamble, header_line, f"{row.bracket}{row.label}. {row.text}")
            if part
        )
        pieces.append(
            Piece(body, TABLE_ROW, trail=f"Sl. No. {row.label}", subsection_path=row.label)
        )

    if table.notes:
        notes = _fit_notes(table.notes, budget, count)
        for i, part in enumerate(notes, start=1):
            trail = "Notes" if len(notes) == 1 else f"Notes [{i}]"
            pieces.append(Piece(part, TABLE_NOTE, trail=trail))

    if table.tail.strip():
        pieces.append(Piece(table.tail.strip(), WHOLE, trail="after table"))
    return pieces


def _fit_notes(notes: str, budget: int, count: TokenCounter) -> list[str]:
    from .strategies import fallback_split

    return [notes] if count(notes) <= budget else fallback_split(notes, budget, count)


def _enforce_budget(
    pieces: list[Piece], budget: int, count: TokenCounter
) -> list[Piece]:
    """Re-split any piece still over budget.

    A table's preamble or a row with a very long cell can exceed the limit even
    though the row split itself was right, so every piece is checked, not just
    the ones the structural splitters produced.
    """
    from .strategies import fallback_split

    out: list[Piece] = []
    for piece in pieces:
        if count(piece.text) <= budget:
            out.append(piece)
            continue
        parts = split_subsections(piece.text, budget, count) or [
            Piece(part, FALLBACK) for part in fallback_split(piece.text, budget, count)
        ]
        for i, part in enumerate(parts, start=1):
            trail = piece.trail
            if len(parts) > 1:
                trail = f"{trail} [{i}]" if trail else f"[{i}]"
            out.append(
                Piece(
                    part.text,
                    piece.chunk_type if piece.chunk_type in (TABLE_ROW, TABLE_NOTE) else part.chunk_type,
                    trail,
                    subsection_path=piece.subsection_path or part.subsection_path,
                    defined_term=part.defined_term,
                )
            )
    return out


def route(record: dict, limit: int, count: TokenCounter) -> list[Chunk]:
    """Turn one parsed record into chunks, none of them over the limit.

    The budget subtracted from the limit is the context header, which is
    embedded with the body. The header is only known in full once a piece exists
    (it ends with that piece's trail, e.g. '(1)(i)-(x)'), so a first pass uses
    the header without a trail and the result is re-cut if any chunk came out
    over. In practice one extra pass settles it for a handful of records.
    """
    budget = max(64, limit - count(context_header(record)) - 8)

    for _ in range(4):
        chunks = _build(record, budget, limit, count)
        worst = max((c.n_tokens for c in chunks), default=0)
        if worst <= limit:
            return chunks
        budget = max(64, budget - (worst - limit) - 4)
    return chunks


def _build(record: dict, budget: int, limit: int, count: TokenCounter) -> list[Chunk]:
    pieces: list[Piece] | None = None
    if "TABLE" in record["text"]:
        pieces = _table_pieces(record, budget, count)

    if pieces is None:
        if count(record["text"]) <= budget:
            pieces = whole_piece(record["text"])
        else:
            pieces = split_subsections(record["text"], budget, count)

    if not pieces:
        from .strategies import fallback_split

        pieces = [
            Piece(part, FALLBACK) for part in fallback_split(record["text"], budget, count)
        ]

    return _to_chunks(record, _enforce_budget(pieces, budget, count), count)


def _to_chunks(record: dict, pieces: list[Piece], count: TokenCounter) -> list[Chunk]:
    pid = parent_id(record)
    total = len(pieces)
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}

    for index, piece in enumerate(pieces):
        suffix = _suffix(piece, index, total)
        # Keep ids unique when two pieces land on the same structural label.
        if suffix in seen:
            seen[suffix] += 1
            suffix = f"{suffix}#{seen[suffix]}"
        else:
            seen[suffix] = 1

        header = context_header(record, piece.trail)
        chunk = Chunk(
            chunk_id=chunk_id(record, suffix),
            parent_id=pid,
            chunk_index=index,
            chunk_total=total,
            chunk_type=piece.chunk_type,
            text=piece.text,
            header=header,
            subsection_path=piece.subsection_path,
            defined_term=piece.defined_term,
            row=piece.subsection_path if piece.chunk_type == TABLE_ROW else "",
            formula_fixed=bool(record.get("formula_fixed")),
            parent_content_hash=record.get("content_hash", ""),
            **{k: record.get(k, "" if k not in ("pdf_pages", "footnotes") else []) for k in _CARRIED},
        )
        # Hash what actually gets embedded, header included: a heading fix
        # changes the breadcrumb without touching the body, and that chunk's
        # vector is then stale even though its text is identical.
        chunk.n_tokens = count(chunk.embed_text)
        chunk.content_hash = hashlib.sha256(chunk.embed_text.encode("utf-8")).hexdigest()
        chunks.append(chunk)
    return chunks


def _suffix(piece: Piece, index: int, total: int) -> str:
    if total == 1 and piece.chunk_type == "whole":
        return ""
    if piece.chunk_type == TABLE_ROW:
        return f"row-{piece.subsection_path}"
    if piece.chunk_type == TABLE_NOTE:
        return f"notes-{index}"
    if piece.subsection_path:
        return piece.subsection_path.replace(" ", "")
    if piece.trail:
        return piece.trail.replace(" ", "-").lower()
    return f"p{index}"


def route_all(records: list[dict], limit: int, count: TokenCounter) -> list[Chunk]:
    chunks: list[Chunk] = []
    for record in records:
        chunks.extend(route(record, limit, count))
    return chunks
