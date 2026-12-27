"""Check parsed records against the PDF they came from.

The chunk validator compares chunks with records, so text the parser drops is
invisible to it. This compares records with the PDF. It deliberately does not
use the parsers' own line filtering, so it cannot repeat their mistakes.
"""

from __future__ import annotations

import re
from collections import Counter

from section_zero.rag.ingestion.pdf_text import is_marker, sized_lines

NUMBER = re.compile(r"\d+")
# Page furniture, the only text a parser may drop besides footnote markers.
FURNITURE = re.compile(
    r"^Income Tax Department$|^Ministry of Finance, Government of India$"
    r"|^Page \d+ of \d+$|^Downloaded/Printed on .* from www\.incometaxindia\.gov\.in.*$"
    r"|Downloaded/Printed from www\.incometaxindia\.gov\.in|<div style[^>]*>"
)
TEXT_FIELDS = (
    "number", "heading", "text", "chapter_number", "chapter_title", "part_number",
    "part_title", "sub_part_letter", "sub_part_title", "see_section",
)


def source_lines(pages) -> list[str]:
    """The lines on these PDF pages that must survive into the record."""
    out = []
    for page in pages:
        for text, size in sized_lines(page):
            text = FURNITURE.sub("", text).strip()
            if text and not is_marker(text, size):
                out.append(text)
    return out


def without_title_block(lines: list[str], record: dict) -> list[str]:
    """Section 1 and rule 1 share a page with the document's own title ("[30 OF
    2025]"), left out of the record on purpose. Skip the lines above the heading."""
    if record["number"] == "1" and record["heading"] in lines:
        return lines[lines.index(record["heading"]):]
    return lines


def missing_numbers(lines: list[str], record: dict) -> Counter:
    """Numbers printed in the source more often than they appear in the record.
    Counted, not just looked up: one surviving "40" must not hide 122 lost ones."""
    kept = " ".join([str(record.get(f) or "") for f in TEXT_FIELDS] + list(record.get("footnotes") or []))
    return Counter(NUMBER.findall(" ".join(lines))) - Counter(NUMBER.findall(kept))


def check_against_pdf(records: list[dict], pdf) -> list[str]:
    """One problem per record that lost numbers, and one if any PDF page belongs
    to no record. Hand-corrected formula records are checked like any other."""
    problems = []
    for record in records:
        lines = source_lines(pdf[n - 1] for n in record["pdf_pages"])
        lost = missing_numbers(without_title_block(lines, record), record)
        if lost:
            shown = ", ".join(f"{n} (x{c})" for n, c in lost.most_common(6))
            problems.append(
                f"{record['kind']} {record['number']}: {sum(lost.values())} number(s) "
                f"in the PDF but not in the record: {shown}"
            )
    unused = set(range(1, len(pdf) + 1)) - {n for r in records for n in r["pdf_pages"]}
    if unused:
        problems.append(f"PDF pages in no record: {sorted(unused)[:20]}")
    return problems
