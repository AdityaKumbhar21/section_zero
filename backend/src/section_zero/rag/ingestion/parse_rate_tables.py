"""Rebuild the depreciation tables in Appendices I and II from page positions.

Flattened, these tables lose which heading an item belongs to. On the page it is
plain: indentation shows nesting and rates share one column. As in
parse_tables.py the result is a guess, so it is proved or not returned at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from section_zero.rag.ingestion.pdf_text import Line

# New rows sit 13.8pt apart; the wrapped lines of one row sit 9.5pt apart.
WRAP_GAP = 11.5
RATE = re.compile(r"\d+(?:\.\d+)?")
PART = re.compile(r"PART [A-Z]")
PAREN = r"\((?:[ivx]+|[a-z]|\d+)\)"
LABEL = re.compile(rf"{PAREN}|[IVX]+\.?|[A-Z]\.|\d+\.?")
# "(m) Marine outfall systems": label and text printed as one piece.
INLINE_LABEL = re.compile(rf"({PAREN})\s+(.+)", re.S)


@dataclass
class Entry:
    """One printed row: a heading if it has no rate, an item if it has one."""

    labels: list[str]
    text: str
    x: float                 # how far its first label is indented
    rate: str = ""
    path: str = ""
    under: tuple[str, ...] = ()
    has_items: bool = False

    @property
    def name(self) -> str:
        return " ".join([*self.labels, self.text]).strip()


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _rows(pages: list[list[Line]]) -> list[tuple[float, list[Line]]]:
    """Lines grouped into printed rows, each with its distance from the row
    above. The first row on a page has distance 0."""
    out = []
    for page in pages:
        last = None
        for line in sorted(page, key=lambda ln: ln.y):
            if last is not None and line.y - last < 1:
                out[-1][1].append(line)
                continue
            out.append((line.y - last if last is not None else 0.0, [line]))
            last = line.y
    # Sorted by x only once grouped: cells of one row differ slightly in height.
    return [(gap, sorted(cells, key=lambda ln: ln.x)) for gap, cells in out]


def _entry(cells: list[Line], rate: str) -> Entry:
    """Split a row's cells into leading labels and text: "2", "(i)", "Motor cars"."""
    labels, texts = [], [c.text for c in cells]
    while texts:
        inline = INLINE_LABEL.fullmatch(texts[0])
        if LABEL.fullmatch(texts[0]):
            labels.append(texts.pop(0))
        elif inline:
            labels.append(inline.group(1))
            texts[0] = inline.group(2)
        else:
            break
    return Entry(labels, " ".join(texts), cells[0].x, rate)


def _expand(entry: Entry, cells: list[Line]) -> list[Entry]:
    """A row such as "2 (i) Motor cars" opens item 2 and its sub-item (i) at
    once, so it becomes an unnamed heading plus an item."""
    if len(entry.labels) < 2:
        return [entry]
    outer = [Entry([lab], "", entry.x + i / 10) for i, lab in enumerate(entry.labels[:-1])]
    # The inner label's own indent when printed separately, else just inside.
    inner_x = cells[len(outer)].x if len(cells) > len(entry.labels) else entry.x + 1
    return [*outer, Entry(entry.labels[-1:], entry.text, inner_x, entry.rate)]


def _short(label: str) -> str:
    bare = label.strip("().")
    return f"({bare})" if not re.fullmatch(r"[IVX]+", bare) else bare


def _nest(entries: list[Entry]) -> None:
    """Fill in each entry's headings from indentation. An item with a rate never
    counts as a heading: Appendix II indents "Underground cable" below the
    already rated "Batteries", and it is not a kind of battery."""
    stack: list[Entry] = []
    for entry in entries:
        while stack and (stack[-1].rate or stack[-1].x >= entry.x):
            stack.pop()
        entry.under = tuple(e.name for e in stack)
        entry.path = "".join(_short(lab) for e in [*stack, entry] for lab in e.labels)
        for heading in stack:
            heading.has_items = True
        stack.append(entry)


def parse_rate_table(pages: list[list[Line]], text: str) -> dict | None:
    """Return {"rows": [...], "notes": str} for an appendix whose record text is
    `text`, or None if the reading cannot be proved. `pages` are its lines with
    the page furniture and title already removed."""
    rows, notes = [], []
    part, columns = [], ""
    header: list[Line] = []
    rate_x = None
    state = "title"
    entries: list[Entry] = []
    sections: list[tuple[str, str, list[Entry]]] = []

    for gap, cells in _rows(pages):
        first = cells[0].text
        if state != "notes" and PART.fullmatch(first):
            state, part = "title", []
        if first == "Notes:":
            state = "notes"
        if state == "title" and first.startswith("S. No."):
            state, header = "header", []

        if state == "title":
            part.append(first)
        elif state == "header":
            header += cells
            if cells[-1].text == "(3)":
                rate_x = cells[-1].x
                named = [c for c in header if not re.fullmatch(r"\(\d\)", c.text)]
                left = [c.text for c in named if c.x < rate_x - 2]
                right = " ".join(c.text for c in named if c.x >= rate_x - 2)
                columns = " | ".join([*left, right])
                entries, state = [], "body"
                sections.append((" ".join(part), columns, entries))
        elif state == "notes":
            wrapped = 0 < gap < WRAP_GAP
            line = " ".join(c.text for c in cells)
            if wrapped and notes:
                notes[-1] += " " + line
            else:
                notes.append(line)
        else:
            rates = [c.text for c in cells if abs(c.x - rate_x) < 2]
            left = [c for c in cells if abs(c.x - rate_x) >= 2]
            if len(rates) > 1 or not left or (rates and not RATE.fullmatch(rates[0])):
                return None
            if entries and not rates and 0 < gap < WRAP_GAP:
                entries[-1].text += " " + " ".join(c.text for c in left)
                continue
            entry = _entry(left, rates[0] if rates else "")
            entries += _expand(entry, left)

    if not sections or not _proved(sections, notes, text):
        return None
    for part_name, column_names, found in sections:
        rows += [
            {"part": part_name, "columns": column_names, "under": list(e.under),
             "path": e.path, "text": e.name, "rate": e.rate}
            for e in found if e.rate
        ]
    return {"rows": rows, "notes": "\n".join(notes)}


def _proved(sections, notes: list[str], text: str) -> bool:
    """Nest every section, then check that no heading is empty and that the
    pieces, joined in printed order, equal the record's text exactly."""
    rebuilt = ""
    for part, columns, entries in sections:
        _nest(entries)
        if not entries or any(not e.rate and not e.has_items for e in entries):
            return False
        rebuilt += part + columns.replace("|", "") + "(1)(2)(3)"
        rebuilt += "".join(e.name + e.rate for e in entries)
    return _squash(rebuilt + "".join(notes)) == _squash(text)
