"""Reading lines out of the official PDFs, shared by both parsers."""

from __future__ import annotations

import re

INVISIBLE = re.compile(r"[\u00ad\u200b\u200c\u200d\ufeff]")
MARKER_TEXT = re.compile(r"^\d{1,2}[a-z]?$")
# Footnote markers are printed at 7.1pt and body text at 8.5pt. Text alone
# cannot tell marker "5" from a 5% depreciation rate; size can.
MARKER_MAX_SIZE = 7.8


def is_marker(text: str, size: float) -> bool:
    """True for a footnote reference number on its own line. A number at body
    size is table data (a rate, a row number) and must be kept."""
    return size < MARKER_MAX_SIZE and MARKER_TEXT.match(text) is not None


def sized_lines(page) -> list[tuple[str, float]]:
    """Every non-empty line on a page with its largest font size, in the same
    order as page.get_text(). Invisible characters are removed."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            raw = "".join(span["text"] for span in line["spans"])
            text = INVISIBLE.sub("", raw).replace("\u00a0", " ").strip()
            if text:
                out.append((text, max(s["size"] for s in line["spans"] if s["text"].strip())))
    return out
