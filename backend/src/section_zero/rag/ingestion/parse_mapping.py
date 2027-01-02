"""Read ICAI's table of which 1961 Act sections became which 2025 Act sections.

The table has printed lines, so each cell is read from its box on the page. An old
section printed beside several new ones is linked to all of them. Only the number
pairs are kept: the booklet's own text is ICAI's.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

TITLES = {"section": "Sections of the Income-tax Act, 2025 vis-a-vis",
          "schedule": "Schedules to the Income-tax Act, 2025 vis-a-vis"}
OLD = re.compile(r"\d+[A-Z]*(?:-[A-Z]+)?(?:\([0-9A-Za-z]+\))*")
SCHEDULE = re.compile(r"^SCHEDULES?\s*[–-]?\s*([IVX]+)\b", re.I)


class Pair(NamedTuple):
    """One old section and one place it went. `row` is the line of a schedule's table."""

    old: str
    new: str
    row: str
    page: int


def plain(section: str) -> str:
    """The way we store an old section: "194-IA" and "194IA" are the same one."""
    return re.sub(r"[-–\s]", "", section)


def _bands(lines: list[tuple], left: float, right: float) -> list[tuple[float, float]]:
    """The top and bottom of each cell in the column between these two edges."""
    ys = sorted({y for y, x0, x1 in lines if x0 <= left + 6 and x1 >= right - 6})
    merged = [y for i, y in enumerate(ys) if i == 0 or y - ys[i - 1] > 3]
    return list(zip(merged, merged[1:]))


def _text(words: list[tuple], left: float, right: float, top: float, bottom: float) -> str:
    inside = [w for w in words
              if left - 1 <= (w[0] + w[2]) / 2 <= right + 1 and top <= (w[1] + w[3]) / 2 <= bottom]
    return " ".join(w[4] for w in sorted(inside, key=lambda w: (round(w[1] / 4), w[0])))


def read_page(page) -> tuple[str, list[tuple[str, str, str]]] | None:
    """The kind of page, and its (new, title, old) cells side by side. None for other pages."""
    flat = " ".join(page.get_text().split())
    kind = next((k for k, title in TITLES.items() if title in flat), None)
    if kind is None:
        return None
    lines, edges = [], {}
    for drawing in page.get_drawings():
        box = drawing["rect"]
        if box.height < 2 and box.width > 8:
            lines.append((box.y0, box.x0, box.x1))
        if box.width < 2 and box.height > 4:
            edges[round(box.x0)] = edges.get(round(box.x0), 0) + box.height
    xs = [x for i, x in enumerate(sorted(edges)) if i == 0 or x - sorted(edges)[i - 1] > 3]
    words = page.get_text("words")
    new_cells = [(a, b, _text(words, xs[0], xs[1], a, b)) for a, b in _bands(lines, xs[0], xs[1])]
    old_cells = [(a, b, _text(words, xs[-2], xs[-1], a, b)) for a, b in _bands(lines, xs[-2], xs[-1])]
    old_cells = [c for c in old_cells if "1961" not in c[2] and "Parallel" not in c[2] and c[2] != "E"]
    rows = []
    for top, bottom, new in new_cells:
        beside = [old for a, b, old in old_cells if min(b, bottom) - max(a, top) > 4]
        title = _text(words, xs[1], xs[2], top, bottom)
        rows.append((new, title, " ; ".join(o for o in beside if o)))
    return kind, rows


def parse(path: Path) -> tuple[list[Pair], list[str], set[str]]:
    """The pairs, any words in the old column that are not section numbers, and
    every new section the table lists, so the caller can prove nothing was missed."""
    import pymupdf

    pairs, odd, listed = [], [], set()
    section = schedule = row = group = ""
    for number, page in enumerate(pymupdf.open(path), 1):
        read = read_page(page)
        if read is None:
            continue
        kind, rows = read
        for new, title, old in rows:
            if kind == "section":
                found = re.match(r"(\d+[A-Z]*)\b", new)
                if found:
                    section, old = found[1], old or group
                    listed.add(section)
                elif new or re.match(r"\d+\.", title):
                    # A chapter's range, or a heading such as "1. Registration", whose
                    # old sections cover every new section listed under it.
                    group = "" if new else old
                    continue
                target, line = f"section {section}", ""
            else:
                name = SCHEDULE.match(new) or SCHEDULE.match(title)
                if name:
                    schedule, row = name[1].upper(), ""
                    listed.add(f"Schedule {schedule}")
                elif re.fullmatch(r"\d+[A-Z]?\.?", new):
                    row = new.rstrip(".")
                target, line = f"Schedule {schedule}", row
            joined = re.sub(r"\s+(?=\()|(?<=\()\s+|\s+(?=\))", "", old)
            if " to " in f" {joined} ":
                odd.append(f"p{number} {target} {line}: {old}")
                joined = re.sub(r"[^\s,;]+ to [^\s,;]+", "", joined)  # its ends alone would mislead
            pairs += [Pair(plain(o), target, line, number) for o in OLD.findall(joined)]
            rest = re.sub(r"[\s;,&.]|and", "", OLD.sub("", joined))
            if rest:
                odd.append(f"p{number} {target} {line}: {old}")
    return list(dict.fromkeys(pairs)), odd, listed
