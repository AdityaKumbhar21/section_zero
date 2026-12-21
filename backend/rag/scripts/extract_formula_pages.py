"""
Collect the pages that hold formulas into one small PDF, so they can be
checked and typed up.

- Act: records flagged has_image (a formula drawn as a picture) -> the pages
  of that section that actually contain a picture.
- Rules: records flagged possible_formula -> the pages of that rule whose text
  contains a formula line.

Usage:
    uv run python extract_formula_pages.py ACT.pdf RULES.pdf
Output:
    formula_pages.pdf   (upload this)
    formula_pages.txt   (which page of formula_pages.pdf is which section/rule)
"""

import json
import re
import sys

import pymupdf

FORMULA_HINT = re.compile(r"\bformula\b|[A-Z]\s*[×x]\s*$|=\s*\(?[A-Z]\b", re.MULTILINE)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def main(act_pdf, rules_pdf):
    out = pymupdf.open()
    index = []

    jobs = [
        (act_pdf, "/Users/adityakumbhar/Developer/section_zero/backend/rag/ingestion/data/parsed/act_2025.jsonl", "Act", lambda r: r.get("has_image"),
         lambda page: len(page.get_images()) > 0),
        (rules_pdf, "/Users/adityakumbhar/Developer/section_zero/backend/rag/ingestion/data/parsed/rules_2026.jsonl", "Rule", lambda r: r.get("possible_formula"),
         lambda page: bool(FORMULA_HINT.search(page.get_text()))),
    ]

    for pdf_path, jsonl, label, flagged, page_has_it in jobs:
        src = pymupdf.open(pdf_path)
        for rec in load(jsonl):
            if not flagged(rec):
                continue
            pages = [p for p in rec["pdf_pages"] if page_has_it(src[p - 1])] or rec["pdf_pages"][:1]
            for p in pages:
                out.insert_pdf(src, from_page=p - 1, to_page=p - 1)
                index.append(f"page {len(out):>3} of formula_pages.pdf = {label} {rec['number']} "
                             f"(original PDF page {p})")

    out.save("formula_pages.pdf")
    with open("formula_pages.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(index) + "\n")
    print(f"wrote formula_pages.pdf with {len(out)} pages; index in formula_pages.txt")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])