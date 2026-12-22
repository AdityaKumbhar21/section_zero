"""Recovering table rows from flattened PDF text.

Part of ingestion, not chunking: "this unit holds a table with these 43 verified
rows" is a fact about the document, useful to anything that reads the corpus --
the chunker, the mapping lookups, the evals. Whether a recovered table is worth
splitting by row is a separate, chunking-side policy and lives in router.py.

pymupdf cannot do this natively on these PDFs: the tables carry no detectable
ruling lines, so find_tables(strategy="lines") returns nothing and
strategy="text" returns a meaningless 87x14 grid for Schedule III and nothing at
all for rule 6. Hence the text-pattern recovery below, with proof.

The parsers flatten tables -- pymupdf gives no cell structure -- and the Act and
Rules PDFs flatten them two different ways:

*own-line*   one cell per line, as in the schedules::

        TABLE
        Sl. No.
        Income not to be included in
        total income
        Eligible persons
        A
        B
        C
        1.
        Any sum received by a member
        from Hindu undivided family.

*inline*     the whole table on a single line, as in most rules::

        TABLE Sl. No. Nature of Assets Period of holding A B C 1. Shares or
        debentures of a company... 2. Capital asset declared under...

Neither shape has a reliable row delimiter, so the parse is a guess -- and a bad
guess silently mangles legal text, which is worse than not splitting at all.
Hence this module *proves* its guess before returning it:

1. the recovered row labels must run 1, 2, 3 ... in order, allowing inserted
   rows such as 38A, 38B after 38 (a false split on a year like "...in 2016. The
   assessee..." breaks the sequence immediately, and so does the amendment
   footnote "37. Sl. Nos. 38A to 38D inserted by..." printed below a table);
2. there must be at least two rows;
3. joining the recovered pieces back together must reproduce the table span
   character for character, ignoring whitespace -- so nothing is dropped or
   duplicated.

If any check fails, ``parse_table`` returns None and the caller falls back to
ordinary structural splitting: the table is still chunked, just not by row. A
record holding more than one table fails check 3 and so falls back too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

OWN_LINE_MARKER = re.compile(r"(?m)^TABLE\s*$")
INLINE_MARKER = re.compile(r"(?m)^TABLE\b|(?<=\s)TABLE(?=\s)")
# A column-letter run, "A B C D", on one line (inline shape only).
COL_RUN_INLINE = re.compile(r"(?<![A-Za-z])((?:[A-Z][ \t]+){1,7}[A-Z])(?![A-Za-z])")
ROW_INLINE = re.compile(r"(?:(?<=\s)|^)(\d{1,3}[A-Z]*)\.\s")
# The optional "[" marks a row inserted by an amendment; it is kept on the cell
# text so the losslessness check below stays exact (its "]" is already in there).
ROW_OWN_LINE = re.compile(r"^(\[?)(\d{1,3}[A-Z]*)\.\s*(.*)$")
# "Note 1.—", "Notes:", "[Note 12:", "Explanation.—"
NOTE_START = re.compile(r"^\[?(Notes?\b|Explanation\b|\*)", re.I)
_LABEL = re.compile(r"^(\d{1,3})([A-Z]*)$")


@dataclass
class Row:
    label: str          # the Sl. No., e.g. "7" or "38A"
    text: str           # the row's cells, flattened
    bracket: str = ""   # "[" when an amendment inserted this row


@dataclass
class Table:
    preamble: str = ""                              # text before TABLE
    column_header: str = ""                         # header cells, joined
    rows: list[Row] = field(default_factory=list)
    notes: str = ""                                 # notes below the table
    tail: str = ""                                  # text after the table ends
    shape: str = ""                                 # inline | own-line

    def coverage(self, text: str) -> float:
        """Share of the unit's characters the table accounts for."""
        inside = _normalise(
            self.column_header
            + "".join(r.label + r.text for r in self.rows)
            + self.notes
        )
        return len(inside) / max(1, len(_normalise(text)))


def _normalise(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _sequential(labels: list[str]) -> bool:
    """True for 1, 2, 3 ... N, allowing inserted rows (38, 38A, 38B, 39)."""
    base, suffix = 0, ""
    for label in labels:
        m = _LABEL.match(label)
        if not m:
            return False
        n, suf = int(m.group(1)), m.group(2)
        if n == base + 1:
            # The next row, with or without a letter: an amendment may both
            # omit row 2 and insert row 2A in its place.
            base, suffix = n, suf
        elif n == base and suf and suf > suffix:
            suffix = suf
        else:
            return False
    return base >= 1


def _lossless(table: Table, body: str) -> bool:
    """Every character of the table span must survive exactly once."""
    rebuilt = _normalise(
        table.column_header.replace("|", "")
        + "".join(r.bracket + r.label + "." + r.text for r in table.rows)
        + table.notes
        + table.tail
    )
    return rebuilt == _normalise(body)


def _bound_last_row(rows: list[Row]) -> str:
    """Cut the final row where the table actually stops, and return the rest.

    The inline parser has no end marker, so the last row absorbs everything that
    follows the table -- in Act s.2 that is 49,000 characters of definitions
    hanging off a three-cell population/distance table. A real cell is about the
    size of its neighbours, so when the last one dwarfs them it is cut at its
    first line break and the remainder is handed back as the table's tail.
    """
    if len(rows) < 2:
        return ""
    others = sorted(len(r.text) for r in rows[:-1])
    typical = others[len(others) // 2]
    last = rows[-1]
    if len(last.text) <= max(3 * typical, typical + 500):
        return ""
    head, sep, tail = last.text.partition("\n")
    if not sep:
        return ""
    rows[-1] = Row(last.label, head, last.bracket)
    return tail


def _parse_own_line(text: str) -> Table | None:
    lines = text.split("\n")
    m = OWN_LINE_MARKER.search(text)
    if not m:
        return None
    start = text[: m.start()].count("\n")
    preamble = "\n".join(lines[:start]).strip()
    body_lines = lines[start + 1:]

    # Header cells run until the column-letter block (A, B, C ... each alone).
    letters = [i for i, ln in enumerate(body_lines) if re.fullmatch(r"[A-Z]", ln.strip())]
    if len(letters) < 2 or letters != list(range(letters[0], letters[0] + len(letters))):
        return None
    header_cells = body_lines[: letters[0]]
    column_letters = [body_lines[i].strip() for i in letters]
    rest = body_lines[letters[-1] + 1:]

    rows: list[Row] = []
    notes: list[str] = []
    current: list[str] = []
    label: str | None = None
    bracket = ""
    in_notes = False

    for ln in rest:
        s = ln.strip()
        if NOTE_START.match(s):
            in_notes = True
        if in_notes:
            notes.append(ln)
            continue
        row = ROW_OWN_LINE.match(s)
        if row:
            if label is not None:
                rows.append(Row(label, "\n".join(current).strip(), bracket))
            bracket, label, first = row.group(1), row.group(2), row.group(3)
            current = [first] if first else []
            continue
        current.append(ln)
    if label is not None:
        rows.append(Row(label, "\n".join(current).strip(), bracket))

    if len(rows) < 2 or not _sequential([r.label for r in rows]):
        return None

    table = Table(
        preamble=preamble,
        column_header=" | ".join(
            c.strip() for c in header_cells + column_letters if c.strip()
        ),
        rows=rows,
        notes="\n".join(notes).strip(),
        shape="own-line",
    )
    return table if _lossless(table, "\n".join(body_lines)) else None


def _parse_inline(text: str) -> Table | None:
    m = INLINE_MARKER.search(text)
    if not m:
        return None
    preamble, body = text[: m.start()], text[m.end():]

    col = COL_RUN_INLINE.search(body)
    if not col:
        return None
    header, rest = body[: col.start()], body[col.end():]

    marks = list(ROW_INLINE.finditer(rest))
    if len(marks) < 2:
        return None
    labels = [mk.group(1) for mk in marks]

    # Keep the longest leading run that is a valid sequence; prose below a table
    # often contains "12. " style text that must not be read as a row.
    keep = len(labels)
    while keep >= 2 and not _sequential(labels[:keep]):
        keep -= 1
    if keep < 2:
        return None
    marks, labels = marks[:keep], labels[:keep]

    rows: list[Row] = []
    for i, mk in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(rest)
        rows.append(Row(labels[i], rest[mk.end(): end].strip()))

    tail = _bound_last_row(rows)
    table = Table(
        preamble=preamble.strip(),
        column_header=re.sub(r"\s+", " ", (header + " " + col.group(1)).strip()),
        rows=rows,
        tail=tail,
        shape="inline",
    )
    return table if _lossless(table, body) else None


def parse_table(text: str) -> Table | None:
    """Return a verified Table, or None when the text cannot be split safely.

    The shape is decided by the marker: a line that is exactly "TABLE" means the
    own-line shape, and that parser alone is used -- otherwise the inline
    parser's whitespace-tolerant column run would also match letters sitting on
    separate lines and produce a plausible but wrong split.
    """
    if OWN_LINE_MARKER.search(text):
        return _parse_own_line(text)
    return _parse_inline(text)
