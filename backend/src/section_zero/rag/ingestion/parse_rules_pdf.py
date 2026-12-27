"""
Parse the Income-tax Rules, 2026 PDF (as downloaded from incometaxindia.gov.in)
into one clean record per rule.

Same idea as parse_act_pdf.py: the official PDF is the website's rule pages
printed one after another. Every rule starts on a new page and every page ends
with a footer like

    Income Tax Department
    Ministry of Finance, Government of India
    Downloaded/Printed on 25/08/2026, 10:41 am from www.incometaxindia.gov.in
    Page 1 of 3

"Page 1 of N" marks the start of a new rule, so we split on the footers.

What is different from the Act:
- Rule 1 opens with the Rules' own title block ("INCOME-TAX RULES, 2026",
  "[G.S.R. 198(E), DATED 20-3-2026]", "In exercise of powers ...").
- The end of the PDF may hold appendices ("APPENDIX I" ...) and forms
  ("FORM NO. 1" ...) instead of schedules. They are kept as their own kinds.
- Some formulas are printed as text and come out scrambled (rule 12's
  "A × B/C" becomes "A × B C"). Those rules are flagged for a manual check.

Usage:
    uv pip install pymupdf
    python parse_rules_pdf.py path/to/Income-tax-Rules-2026.pdf  [out.jsonl]

Output: data/parsed/rules_2026.jsonl and a validation report.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pymupdf  # PyMuPDF

from section_zero.rag.ingestion.parse_rate_tables import parse_rate_table
from section_zero.rag.ingestion.pdf_text import is_marker, placed_lines, sized_lines

DOC = "rules_2026"
LABEL = "Income-tax Rules, 2026"
URL = "https://www.incometaxindia.gov.in/income-tax-rule-2026"
EXPECTED_RULES = 341  # the website's rule list showed "341 Rules" (Dec 2026)

# --- footer -----------------------------------------------------------------
FOOTER_PAGE = re.compile(r"^Page (\d+) of (\d+)$")
FOOTER_LINES = (
    re.compile(r"^Income Tax Department$"),
    re.compile(r"^Ministry of Finance, Government of India$"),
    re.compile(r"^Downloaded/Printed on .* from www\.incometaxindia\.gov\.in"),
)

# A second banner the Rules PDF carries that the Act PDF does not. Unlike the
# "Downloaded/Printed on <date> from ..." footer above, this one has no date,
# drags an HTML fragment behind it, and the extractor usually merges it into the
# middle of a body line -- so the ^-anchored FOOTER_LINES patterns never see it.
# Left in, it lands inside the text of almost every rule, at each page break.
BANNER_INLINE = (
    re.compile(r"Downloaded/Printed from www\.incometaxindia\.gov\.in\s*"),
    re.compile(r"<div style[^>]*>\s*"),
)

# --- structure inside a rule --------------------------------------------------
CHAPTER = re.compile(r"^CHAPTER\s+[IVXLC]+(-[A-Z])?$")
# "12. (1) ...", "4 . For ...", "5.For ...", "12A. ...", "[12A. ..."
RULE_START = re.compile(r"^\[?(\d+[A-Z]*)\s*\.(?!\s*[—–-])(?=\s|$|[A-Z(\[\"'])")
# Part headers inside a chapter: "3.—Some part title"
PART_HEADER = re.compile(r"^\[?(\d+[A-Z]?)\s*\.\s*[—–-]+\s*(.+)$")
# End matter
APPENDIX = re.compile(r"^APPENDIX\s*[-–—]?\s*([IVXLC]+)\b", re.IGNORECASE)
# "(See rule 25)" / "[See rule 25]" -- printed between an appendix's number and
# its title, exactly as the Act prints "[See section 11]" under a schedule.
SEE_RULE = re.compile(r"^[\[(]\s*See\s+(.+?)\s*[\])]$", re.IGNORECASE)
FORM = re.compile(r"^FORM\s+NO\.?\s*([0-9]+[A-Z]*(?:-[A-Z0-9]+)?)\b", re.IGNORECASE)
# Title-block lines that are never part of a heading
TITLE_BLOCK = ("INCOME-TAX RULES", "[G.S.R.", "In exercise of powers", "namely")
# Amendment notes at the end of a rule: "1. Sub. by the ... Rules, 2026 ..."
AMENDMENT_NOTE = re.compile(
    r"^\d+[a-z]?\.\s+(Sub|Subs|Omtt|Omitted|Ins|Inserted|Added|Re-?numbered|Items?|Clauses?|Words?)\b"
)
PARA_START = re.compile(r"^(\[?\(\w{1,6}\)(\s|$)|\[?\d+[A-Za-z]*\.\s|\*|where,|Where,|TABLE\b|\[\*\*\*\])")
ENDS_CLAUSE = re.compile(r"([;:—]|;\s*(or|and))$")
# A formula line such as "A × " or "Fair market value = (A+B)/C"
FORMULA_HINT = re.compile(r"\bformula\b|[A-Z]\s*[×x]\s*$|=\s*\(?[A-Z]\b", re.MULTILINE)


# ---------------------------------------------------------------------------
# Pages -> groups
# ---------------------------------------------------------------------------

def page_lines(page) -> tuple[list[str], int | None, int | None, int]:
    """Return (body lines, k, n, markers removed) for one PDF page, with the
    footer, banner and small-print footnote reference numbers removed."""
    k = n = None
    markers = 0
    body = []
    for ln, size in sized_lines(page):
        for p in BANNER_INLINE:
            ln = p.sub("", ln).strip()
        if not ln:
            continue
        m = FOOTER_PAGE.match(ln)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            continue
        if any(p.match(ln) for p in FOOTER_LINES):
            continue
        if is_marker(ln, size):
            markers += 1
            continue
        body.append(ln)
    return body, k, n, markers


def group_pages(doc) -> list[dict]:
    groups, current = [], None
    for i, page in enumerate(doc):
        body, k, n, markers = page_lines(page)
        if k is None:
            raise ValueError(f"PDF page {i + 1}: no 'Page k of n' footer found")
        if k == 1:
            current = {"pages": [], "expected_pages": n, "lines": [], "images": 0, "markers": 0}
            groups.append(current)
        if current is None:
            raise ValueError(f"PDF page {i + 1}: continuation page before any rule start")
        current["pages"].append(i + 1)
        current["lines"].extend(body)
        current["images"] += len(page.get_images())
        current["markers"] += markers
    return groups


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def join_wrapped(lines: list[str]) -> list[str]:
    out: list[str] = []
    for ln in lines:
        if not out:
            out.append(ln)
            continue
        prev = out[-1]
        lone_marker = re.fullmatch(r"\[?\(\w{1,6}\)\]?", prev) is not None
        if (PARA_START.match(ln) and not lone_marker) or (ENDS_CLAUSE.search(prev) and not lone_marker):
            out.append(ln)
        elif prev.endswith("-"):
            out[-1] = prev + ln
        else:
            out[-1] = prev + " " + ln
    return out


def split_footnotes(lines: list[str]) -> tuple[list[str], list[str]]:
    body, footnotes, in_notes = [], [], False
    for ln in lines:
        if AMENDMENT_NOTE.match(ln):
            in_notes = True
            footnotes.append(ln)
        elif in_notes:
            footnotes[-1] += " " + ln
        elif ln.startswith("*") and not ln.startswith("**"):
            footnotes.append(ln)
        else:
            body.append(ln)
    return body, footnotes


def base_record(group: dict, kind: str, number: str, heading: str, text: str, footnotes: list[str]) -> dict:
    return {
        "doc": DOC,
        "doc_label": LABEL,
        "kind": kind,
        "number": number,
        "heading": heading,
        "text": text,
        "footnotes": footnotes,
        "has_table": bool(re.search(r"\bTABLE\b|Sl\.\s*No", text)),
        "has_image": group["images"] > 0,
        "possible_formula": bool(FORMULA_HINT.search(text)),
        "pdf_pages": group["pages"],
        "page_count_ok": len(group["pages"]) == group["expected_pages"],
        "source_url": URL,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Group -> record
# ---------------------------------------------------------------------------

def parse_end_matter(group: dict, start: int, kind: str, number: str) -> dict:
    """Appendices and forms: keep the text line by line (mostly tables/forms).

    An appendix is printed like a schedule::

        APPENDIX I
        (See rule 25)
        TABLE OF RATES AT WHICH DEPRECIATION IS ADMISSIBLE

    so the see-reference is pulled out into see_section rather than being taken
    for the title, which is the line after it.
    """
    lines = group["lines"][start + 1:]
    see = ""
    i = 0
    if i < len(lines):
        m = SEE_RULE.match(lines[i])
        if m:
            see = m.group(1).strip()
            i += 1
    title = lines[i] if i < len(lines) else ""
    body, footnotes = split_footnotes(lines[i + 1:] if title else lines[i:])
    rec = base_record(group, kind, number, title, "\n".join(body), footnotes)
    rec.update({
        "chapter_number": "", "chapter_title": "", "part_number": "", "part_title": "",
        "see_section": see,
    })
    return rec


def add_rate_rows(rec: dict, doc) -> None:
    """Attach an appendix's table rows, each rate paired with its asset. Leaves
    the record unchanged if the table cannot be read with proof."""
    pages = []
    for number in rec["pdf_pages"]:
        page = doc[number - 1]
        body = set(page_lines(page)[0]) - {rec["heading"]}
        pages.append([
            ln for ln in placed_lines(page)
            if ln.text in body and not APPENDIX.match(ln.text) and not SEE_RULE.match(ln.text)
        ])
    table = parse_rate_table(pages, rec["text"])
    if table:
        rec["rate_rows"], rec["rate_notes"] = table["rows"], table["notes"]


def parse_rule(group: dict) -> dict:
    lines = group["lines"]

    start = next((i for i, ln in enumerate(lines) if RULE_START.match(ln)), None)
    if start is None:
        raise ValueError("no rule-number line found")
    number = RULE_START.match(lines[start]).group(1)

    chapter_number = chapter_title = part_number = part_title = ""
    for i, ln in enumerate(lines[:start]):
        if CHAPTER.match(ln):
            chapter_number = ln
            chapter_title = lines[i + 1] if i + 1 < start else ""
        m = PART_HEADER.match(ln)
        if m:
            part_number, part_title = m.group(1), m.group(2).strip()

    heading_lines = []
    for ln in reversed(lines[:start]):
        if (CHAPTER.match(ln) or PART_HEADER.match(ln) or ln == chapter_title
                or ln.startswith(TITLE_BLOCK) or ln.endswith(":–") or ln.endswith(":—")):
            break
        heading_lines.insert(0, ln)
    heading = " ".join(heading_lines[-2:]).strip()

    body, footnotes = split_footnotes(lines[start:])
    if body:  # "4 . For" / "5.For" -> "4. For" / "5. For"
        body[0] = re.sub(r"^(\[?\d+[A-Z]*)\s*\.\s*", r"\1. ", body[0], count=1)
    # Some rules put the heading on the number line itself:
    #   "225. Procedure for recovery of tax for the purposes of sections 413 and 475."
    #   "(1) Definitions: ..."
    if not heading and body:
        m = re.match(r"^\[?\d+[A-Z]*\.\s+([A-Z][^()]{4,250}?\.)$", body[0])
        if m and (len(body) == 1 or body[1].startswith("(")):
            heading = m.group(1)

    text = "\n".join(join_wrapped(body))

    rec = base_record(group, "rule", number, heading, text, footnotes)
    rec.update({
        "chapter_number": chapter_number,
        "chapter_title": chapter_title,
        "part_number": part_number,
        "part_title": part_title,
        "footnote_markers_removed": group["markers"],
    })
    return rec


def parse_group(group: dict) -> dict:
    for i, ln in enumerate(group["lines"][:8]):
        m = APPENDIX.match(ln)
        if m:
            return parse_end_matter(group, i, "appendix", f"Appendix {m.group(1).upper()}")
        m = FORM.match(ln)
        if m:
            return parse_end_matter(group, i, "form", f"Form No. {m.group(1)}")
        if RULE_START.match(ln):
            break
    return parse_rule(group)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(records: list[dict]) -> None:
    rules = [r for r in records if r["kind"] == "rule"]
    appendices = [r for r in records if r["kind"] == "appendix"]
    forms = [r for r in records if r["kind"] == "form"]
    print(f"\n=== Validation: {LABEL} ===")
    print(f"rules: {len(rules)} (website lists {EXPECTED_RULES})   appendices: {len(appendices)}   forms: {len(forms)}")
    if appendices:
        print("appendices:", ", ".join(a["number"].split()[-1] for a in appendices))

    problems = []
    nums = [r["number"] for r in rules]
    dupes = sorted({n for n in nums if nums.count(n) > 1}, key=lambda x: (len(x), x))
    if dupes:
        problems.append(f"duplicate rule numbers: {dupes[:30]}")
    plain = [int(n) for n in nums if n.isdigit()]
    gaps = sorted(set(range(1, max(plain) + 1)) - set(plain)) if plain else []
    if gaps:
        problems.append(f"missing rule numbers: {gaps[:40]}{' ...' if len(gaps) > 40 else ''}")
    for label, test in [
        ("no heading found", lambda r: not r["heading"]),
        ("page count differs from footer", lambda r: not r["page_count_ok"]),
        ("very short text (<60 chars)", lambda r: len(r["text"]) < 60),
    ]:
        bad = [r["number"] for r in rules if test(r)]
        if bad:
            problems.append(f"{label}: {bad[:30]}")
    images = [r["number"] for r in records if r["has_image"]]
    if images:
        problems.append(f"contain a picture NOT in the text - check by hand: {images[:30]}")
    formulas = [r["number"] for r in rules if r["possible_formula"]]
    if formulas:
        problems.append(f"contain a formula that may be scrambled - check by hand: {formulas[:40]}")

    for p in problems:
        print("  -", p)
    if not problems:
        print("no problems found")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    pdf_path = Path(argv[1])
    out_path = Path(argv[2]) if len(argv) > 2 else Path(f"data/parsed/{DOC}.jsonl")

    doc = pymupdf.open(pdf_path)
    records, errors = [], []
    for g in group_pages(doc):
        try:
            records.append(parse_group(g))
        except ValueError as exc:
            first = g["lines"][:3]
            errors.append(f"pages {g['pages'][:5]}: {exc} | starts with: {first}")

    for rec in records:
        if rec["kind"] == "appendix":
            add_rate_rows(rec, doc)
            print(f"{rec['number']}: {len(rec.get('rate_rows', []))} rate rows")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records to {out_path}")
    for e in errors:
        print("  parse error:", e)
    validate(records)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))