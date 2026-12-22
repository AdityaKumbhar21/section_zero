"""
Parse the Income-tax Act, 2025 PDF (as downloaded from incometaxindia.gov.in)
into one clean record per section.

Why this works: the official PDF is the website's section pages printed one
after another. Every section starts on a new page, and every page ends with a
footer like:

    Income Tax Department
    Ministry of Finance, Government of India
    Downloaded/Printed on 25/08/2026, 10:41 am from www.incometaxindia.gov.in
    Page 1 of 10

"Page 1 of N" marks the start of a new section, and N says how many pages it
has. So we split on the footers, not on the varied text inside.

Usage:
    uv pip install pymupdf
    python parse_act_pdf.py path/to/Income-tax-Act-2025.pdf  [out.jsonl]

Output: data/parsed/act_2025.jsonl (one JSON record per section) and a
validation report printed to the console.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pymupdf  # PyMuPDF

ACT_LABEL = "Income-tax Act, 2025"
ACT_URL = "https://www.incometaxindia.gov.in/income-tax-act-2025"

# --- footer -----------------------------------------------------------------
FOOTER_PAGE = re.compile(r"^Page (\d+) of (\d+)$")
FOOTER_LINES = (
    re.compile(r"^Income Tax Department$"),
    re.compile(r"^Ministry of Finance, Government of India$"),
    re.compile(r"^Downloaded/Printed on .* from www\.incometaxindia\.gov\.in"),
)

# --- structure inside a section ---------------------------------------------
CHAPTER = re.compile(r"^CHAPTER\s+[IVXLC]+(-[A-Z])?$")
# "1. (1) This Act...", "94 . (1) ..." (space before the dot), "428.Without ..."
# (no space after), "80A. ...", "[5A. ..." (inserted). After the dot we need a
# space, a capital, "(" or "[" - never a digit, so "1.5%" does not match.
SECTION_START = re.compile(r"^\[?(\d+[A-Z]*)\s*\.(?!\s*[—–-])(?=\s|$|[A-Z(\[])")
# Part headers inside a chapter: "3.—Representative assessees—Special cases".
# A number, a dot, then a dash: never a section number.
PART_HEADER = re.compile(r"^\[?(\d+[A-Z]?)\s*\.\s*[—–-]+\s*(.+)$")
# A lettered sub-part header, printed on its own line above the section heading:
# "A.—Incomes not to be included in total income". PART_HEADER only matches the
# numbered kind, so without this the line gets glued onto the heading below it.
SUBPART_HEADER = re.compile(r"^([A-Z])\s*\.\s*[—–-]+\s*(.+)$")
# "PART A" on its own line: a division *inside* a schedule, printed above the
# schedule's title. It is all-capitals like the title, so the title scan in
# parse_schedule would otherwise swallow it ("PART A RECOGNISED PROVIDENT FUNDS").
SCHEDULE_PART = re.compile(r"^PART\s+([A-Z])$")
# Schedules: "SCHEDULE II" (also "SCHEDULE-II"), "[See section 11]", an all-caps title.
SCHEDULE = re.compile(r"^SCHEDULE\s*[-–—]?\s*([IVXLC]+)\b")
SEE_SECTION = re.compile(r"^\[\s*See\s+(.*?)\]$", re.IGNORECASE)
# Amendment notes at the end of a section: "1. Sub. by the Act No. 4 of 2026 ..."
AMENDMENT_NOTE = re.compile(
    r"^\d+[a-z]?\.\s+(Sub|Subs|Omtt|Omitted|Ins|Inserted|Added|Re-?numbered|Items?|Clauses?|Words?)\b"
)
# A footnote reference printed on its own line in the body: "1", "2", "3a"
STRAY_MARKER = re.compile(r"^\d{1,2}[a-z]?$")
# Lines that start a new logical paragraph
# A clause marker is followed by a space or ends the line; "(22)(iii)(A)" at the
# start of a wrapped line is a cross-reference, not a new clause.
PARA_START = re.compile(r"^(\[?\(\w{1,6}\)(\s|$)|\[?\d+[A-Za-z]*\.\s|\*|where,|TABLE\b|\[\*\*\*\])")
# A clause really ends with ";", ":", "—", or "; or" / "; and". A bare "or" at the
# end of a line is usually just a wrap ("company or\ninfrastructure fund").
ENDS_CLAUSE = re.compile(r"([;:—]|;\s*(or|and))$")


def page_lines(page) -> tuple[list[str], int | None, int | None]:
    """Return (body lines, k, n) for one PDF page, with the footer removed."""
    # Remove invisible characters (soft hyphen, zero-width spaces, BOM) that the
    # PDF sometimes carries, e.g. "473.\xad Whoever ...".
    raw = re.sub(r"[\u00ad\u200b\u200c\u200d\ufeff]", "", page.get_text())
    lines = [ln.replace("\u00a0", " ").strip() for ln in raw.splitlines()]
    lines = [ln for ln in lines if ln]
    k = n = None
    body = []
    for ln in lines:
        m = FOOTER_PAGE.match(ln)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            continue
        if any(p.match(ln) for p in FOOTER_LINES):
            continue
        body.append(ln)
    return body, k, n


def group_pages(doc) -> list[dict]:
    """Group consecutive pages into sections using the 'Page k of n' footers."""
    groups, current = [], None
    for i, page in enumerate(doc):
        body, k, n = page_lines(page)
        if k is None:
            raise ValueError(f"PDF page {i + 1}: no 'Page k of n' footer found")
        if k == 1:
            current = {"pages": [], "expected_pages": n, "lines": [], "images": 0}
            groups.append(current)
        if current is None:
            raise ValueError(f"PDF page {i + 1}: continuation page before any section start")
        current["pages"].append(i + 1)
        current["lines"].extend(body)
        current["images"] += len(page.get_images())
    return groups


def join_wrapped(lines: list[str]) -> list[str]:
    """Rejoin lines the PDF wrapped mid-sentence; keep real paragraph breaks."""
    out: list[str] = []
    for ln in lines:
        if not out:
            out.append(ln)
            continue
        prev = out[-1]
        lone_marker = re.fullmatch(r"\[?\(\w{1,6}\)\]?", prev) is not None
        new_para = PARA_START.match(ln) and not lone_marker
        if new_para or (ENDS_CLAUSE.search(prev) and not lone_marker):
            out.append(ln)
        elif prev.endswith("-"):
            out[-1] = prev + ln          # "Income-" + "tax" -> "Income-tax"
        else:
            out[-1] = prev + " " + ln
    return out


def split_footnotes(lines: list[str]) -> tuple[list[str], list[str], int]:
    """Separate amendment notes, '*' notes and stray reference numbers from the body."""
    body, footnotes, markers = [], [], 0
    in_notes = False
    for ln in lines:
        if AMENDMENT_NOTE.match(ln):
            in_notes = True
            footnotes.append(ln)
            continue
        if in_notes:
            footnotes[-1] += " " + ln
            continue
        if ln.startswith("*") and not ln.startswith("**"):
            footnotes.append(ln)
            continue
        if STRAY_MARKER.match(ln):
            markers += 1
            continue
        body.append(ln)
    return body, footnotes, markers


def parse_schedule(group: dict, start: int) -> dict:
    """A schedule: 'SCHEDULE II' / '[See section 11]' / TITLE / body (tables, paragraphs)."""
    lines = group["lines"][start:]
    m = SCHEDULE.match(lines[0])
    if m:
        roman, i = m.group(1), 1
    else:
        # No readable "SCHEDULE X" line (it can be drawn as a graphic). The
        # number is filled in afterwards from the schedules around it.
        roman, i = "", 0
    see = ""
    if i < len(lines) and SEE_SECTION.match(lines[i]):
        see = SEE_SECTION.match(lines[i]).group(1)
        i += 1
    # A schedule may open on a division label, e.g. Schedule XI prints
    # "PART A" then "RECOGNISED PROVIDENT FUNDS". The label is not part of the
    # title: it goes back to the top of the body, where "PART B" and "PART C"
    # already sit, so every division of the schedule is marked the same way.
    part_lines = []
    while i < len(lines) and SCHEDULE_PART.match(lines[i]):
        part_lines.append(lines[i])
        i += 1

    title_lines = []
    while (
        i < len(lines)
        and lines[i].upper() == lines[i]
        and re.search(r"[A-Z]", lines[i])
        and not SCHEDULE_PART.match(lines[i])
    ):
        title_lines.append(lines[i])  # titles are in capitals, sometimes over 2 lines
        i += 1
    # Body lines are kept as they are: schedules are mostly tables, and joining
    # wrapped lines across table columns would scramble them. Chunk them later
    # by "Sl. No." row or by paragraph.
    body, footnotes, _ = split_footnotes(part_lines + lines[i:])
    text = "\n".join(body)
    return {
        "doc": "act_2025",
        "doc_label": ACT_LABEL,
        "kind": "schedule",
        "number": f"Schedule {roman}" if roman else "",
        "number_inferred": not roman,
        "heading": " ".join(title_lines).strip(),
        "see_section": see,                      # e.g. "section 11"
        "chapter_number": "",
        "chapter_title": "",
        "text": text,
        "footnotes": footnotes,
        "has_table": bool(re.search(r"\bTable\b|Sl\.\s*No", text, re.IGNORECASE)),
        "has_image": group["images"] > 0,
        "footnote_markers_removed": 0,
        "pdf_pages": group["pages"],
        "page_count_ok": len(group["pages"]) == group["expected_pages"],
        "source_url": ACT_URL,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def parse_group(group: dict) -> dict:
    """Route a page group to the schedule or section parser."""
    lines = group["lines"]
    for i, ln in enumerate(lines[:8]):
        if SCHEDULE.match(ln):
            return parse_schedule(group, i)
        # A schedule whose "SCHEDULE X" label did not come through: it still
        # opens with "[See section ...]" followed by a title in capitals.
        if (SEE_SECTION.match(ln) and i + 1 < len(lines)
                and lines[i + 1].upper() == lines[i + 1] and re.search(r"[A-Z]{3}", lines[i + 1])):
            return parse_schedule(group, i)
        if SECTION_START.match(ln):
            break
    return parse_section(group)


ROMAN = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def roman_to_int(s: str) -> int:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = vals[a]
        total += -v if b != " " and vals.get(b, 0) > v else v
    return total


def int_to_roman(n: int) -> str:
    out = ""
    for v, sym in ROMAN:
        while n >= v:
            out, n = out + sym, n - v
    return out


def fill_schedule_numbers(records: list[dict]) -> None:
    """Give unlabelled schedules a number from their position (before II -> I)."""
    schedules = [r for r in records if r["kind"] == "schedule"]
    for idx, r in enumerate(schedules):
        if r["number"]:
            continue
        nxt = next((s for s in schedules[idx + 1:] if s["number"]), None)
        prv = next((s for s in reversed(schedules[:idx]) if s["number"]), None)
        if nxt:
            gap = schedules.index(nxt) - idx
            n = roman_to_int(nxt["number"].split()[-1]) - gap
        elif prv:
            n = roman_to_int(prv["number"].split()[-1]) + (idx - schedules.index(prv))
        else:
            n = idx + 1
        r["number"] = f"Schedule {int_to_roman(n)}"


def parse_section(group: dict) -> dict:
    lines = group["lines"]

    # 1. Chapter header (only on the first section of each chapter).
    chapter_number = chapter_title = ""
    for i, ln in enumerate(lines):
        if CHAPTER.match(ln):
            chapter_number = ln
            if i + 1 < len(lines):
                chapter_title = lines[i + 1]
            break
        if SECTION_START.match(ln):
            break

    # 2. Section number line; heading = lines between the chapter header, part
    #    header (or the title block) and the number line.
    start = next((i for i, ln in enumerate(lines) if SECTION_START.match(ln)), None)
    if start is None:
        raise ValueError("no section-number line found")
    number = SECTION_START.match(lines[start]).group(1)

    # Part header ("3.—Representative assessees—Special cases"), if any.
    part_number = part_title = ""
    sub_part_letter = sub_part_title = ""
    for ln in lines[:start]:
        m = PART_HEADER.match(ln)
        if m:
            part_number, part_title = m.group(1), m.group(2).strip()
        m = SUBPART_HEADER.match(ln)
        if m:
            sub_part_letter, sub_part_title = m.group(1), m.group(2).strip()

    heading_lines = []
    for ln in reversed(lines[:start]):
        if (CHAPTER.match(ln) or PART_HEADER.match(ln) or SUBPART_HEADER.match(ln)
                or ln == chapter_title
                or ln.startswith(("[AS AMENDED", "BE it enacted", "An Act to"))):
            break
        heading_lines.insert(0, ln)
    # Only the last 1-2 lines before the number line are the heading; anything
    # above is the Act's title block on section 1.
    heading = " ".join(heading_lines[-2:]) if len(heading_lines) > 2 else " ".join(heading_lines)

    # 3. Split body from footnotes.
    body, footnotes, markers = split_footnotes(lines[start:])
    # Normalise "94 . (1)" / "428.Without" to "94. (1)" / "428. Without".
    if body:
        body[0] = re.sub(r"^(\[?\d+[A-Z]*)\s*\.\s*", r"\1. ", body[0], count=1)

    text = "\n".join(join_wrapped(body))
    return {
        "doc": "act_2025",
        "doc_label": ACT_LABEL,
        "kind": "section",
        "number": number,
        "heading": heading.strip(),
        "chapter_number": chapter_number,
        "chapter_title": chapter_title,
        "part_number": part_number,        # e.g. "3" for "3.—Representative assessees..."
        "part_title": part_title,
        "sub_part_letter": sub_part_letter,  # e.g. "A" for "A.—Incomes not to be included..."
        "sub_part_title": sub_part_title,
        "text": text,
        "footnotes": footnotes,
        "has_table": "TABLE" in text,
        "has_image": group["images"] > 0,   # e.g. a formula printed as a picture
        "footnote_markers_removed": markers,
        "pdf_pages": group["pages"],
        "page_count_ok": len(group["pages"]) == group["expected_pages"],
        "source_url": ACT_URL,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def validate(all_records: list[dict]) -> None:
    records = [r for r in all_records if r["kind"] == "section"]
    schedules = [r for r in all_records if r["kind"] == "schedule"]
    print(f"\n=== Validation: {ACT_LABEL} ===")
    print(f"sections parsed: {len(records)}   schedules parsed: {len(schedules)}")
    print("schedules:", ", ".join(s["number"].replace("Schedule ", "") for s in schedules))
    problems = []
    sched_no_title = [s["number"] for s in schedules if not s["heading"]]
    if sched_no_title:
        problems.append(f"schedules with no title found: {sched_no_title}")
    nums = [r["number"] for r in records]
    dupes = sorted({n for n in nums if nums.count(n) > 1})
    if dupes:
        problems.append(f"duplicate section numbers: {dupes[:20]}")
    plain = [int(n) for n in nums if n.isdigit()]
    gaps = sorted(set(range(min(plain), max(plain) + 1)) - set(plain)) if plain else []
    if gaps:
        problems.append(f"missing section numbers: {gaps[:30]}{' ...' if len(gaps) > 30 else ''}")
    bad_pages = [r["number"] for r in records if not r["page_count_ok"]]
    if bad_pages:
        problems.append(f"page count differs from footer: {bad_pages[:20]}")
    no_chapter = [r["number"] for r in records if not r["chapter_number"].strip()]
    if no_chapter:
        problems.append(f"no chapter after forward-fill: {no_chapter[:20]}")
    no_heading = [r["number"] for r in records if not r["heading"]]
    if no_heading:
        problems.append(f"no heading found: {no_heading[:20]}")
    images = [r["number"] for r in all_records if r["has_image"]]
    if images:
        problems.append(f"contain a picture (e.g. a formula) that is NOT in the text - check by hand: {images}")
    for p in problems:
        print("  -", p)
    if not problems:
        print("no problems found")


def forward_fill_structure(records: list[dict]) -> None:
    """Carry chapter / part / sub-part headings down the section sequence.

    Each section is printed on its own page, and the chapter header appears only
    on the page where the chapter *starts* -- so straight out of the parse only
    23 of 537 sections know which chapter they are in. Sections come in document
    order, so the heading last seen applies until another replaces it. A new
    chapter clears the part and sub-part beneath it; a new part clears the
    sub-part. ``structure_inherited`` records whether the heading was printed on
    this section's own page or carried down to it.

    Schedules sit outside the chapter sequence and are left alone.
    """
    chapter_number = chapter_title = ""
    part_number = part_title = ""
    sub_part_letter = sub_part_title = ""

    for r in records:
        if r["kind"] != "section":
            r.setdefault("sub_part_letter", "")
            r.setdefault("sub_part_title", "")
            r.setdefault("structure_inherited", False)
            continue

        printed = False
        if r.get("chapter_number", "").strip():
            chapter_number = r["chapter_number"].strip()
            chapter_title = r.get("chapter_title", "").strip()
            part_number = part_title = ""
            sub_part_letter = sub_part_title = ""
            printed = True
        if r.get("part_title", "").strip():
            part_number = r.get("part_number", "").strip()
            part_title = r["part_title"].strip()
            sub_part_letter = sub_part_title = ""
            printed = True
        if r.get("sub_part_title", "").strip():
            sub_part_letter = r.get("sub_part_letter", "").strip()
            sub_part_title = r["sub_part_title"].strip()
            printed = True

        r["chapter_number"], r["chapter_title"] = chapter_number, chapter_title
        r["part_number"], r["part_title"] = part_number, part_title
        r["sub_part_letter"], r["sub_part_title"] = sub_part_letter, sub_part_title
        r["structure_inherited"] = not printed


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    pdf_path = Path(argv[1])
    out_path = Path(argv[2]) if len(argv) > 2 else Path("data/parsed/act_2025.jsonl")

    doc = pymupdf.open(pdf_path)
    records, errors = [], []
    for g in group_pages(doc):
        try:
            records.append(parse_group(g))
        except ValueError as exc:
            errors.append(f"pages {g['pages']}: {exc}")
    fill_schedule_numbers(records)
    forward_fill_structure(records)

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