"""Context headers and stable chunk ids.

Every chunk carries a one-line breadcrumb that is embedded along with the body:

    Income-tax Act, 2025 › Chapter IV › E.—Capital gains › Section 67: Capital gains › (1)(a)

This is a deterministic stand-in for Anthropic's Contextual Retrieval: instead of
paying an LLM to describe where each chunk sits, the document's own structure
says it. A sub-section chunk that reads only "...shall not apply to a transfer
referred to in clause (b)" is nearly useless on its own; with the breadcrumb it
is self-locating, which is what makes sub-section chunks retrievable at all.

The Act prints chapter and sub-part headers only where they change, so these
fields come from the forward-fill pass in parse_act_pdf.py. The Rules have no
chapters at all, so a rule's breadcrumb is simply doc › unit › trail.
"""

from __future__ import annotations

import re

ARROW = " › "

_CHAPTER_WORD = re.compile(r"^(CHAPTER)\s+(.+)$", re.I)
_UNIT_PREFIX = re.compile(r"^(Schedule|Appendix)\b", re.I)
_UNIT_SPLIT = re.compile(r"^(Schedule|Appendix)\s+(.+)$", re.I)


# Who a unit is for, where only another provision says so. Appendix II prints no hint
# that its rates are for power companies; section 33(2) and rule 25(3) do.
ONLY_FOR = {"rules_2026:appendix-II": "only for an undertaking generating, or generating and "
                                      "distributing, power, under section 33(2)"}


def sentence_case(s: str) -> str:
    """Soften the Act's ALL-CAPS titles; leave mixed-case text untouched.

    The corpus' chapter titles and schedule headings are printed in capitals
    ("INCOMES WHICH DO NOT FORM PART OF TOTAL INCOME"). Capitals cost extra
    tokens and read badly in a breadcrumb. Strings that already contain a
    lowercase letter are returned unchanged, so nothing the draftsman cased
    deliberately is ever rewritten.
    """
    if not s or any(c.islower() for c in s):
        return s
    words = [w if len(w.strip(".,;:\"'()")) == 1 else w.lower() for w in s.split(" ")]
    out = " ".join(words)
    return out[:1].upper() + out[1:]


def _number_slug(number: str) -> str:
    """'Schedule III' -> 'schedule-III', 'Appendix I' -> 'appendix-I', '281A' -> '281A'."""
    n = number.strip().lstrip("[").rstrip("]")
    m = _UNIT_SPLIT.match(n)
    if m:
        return f"{m.group(1).lower()}-{m.group(2).strip()}"
    return n


def parent_id(record: dict) -> str:
    """Stable id for the whole unit: 'act_2025:2', 'act_2025:schedule-III'."""
    return f"{record['doc']}:{_number_slug(record['number'])}"


def chunk_id(record: dict, suffix: str = "") -> str:
    base = parent_id(record)
    return f"{base}:{suffix}" if suffix else base


def unit_label(record: dict) -> str:
    """'Section 2', 'Rule 12', 'Schedule III', 'Appendix I'."""
    kind, number = record["kind"], record["number"].strip()
    if kind in ("schedule", "appendix"):
        return number if _UNIT_PREFIX.match(number) else f"{kind.title()} {number}"
    return f"{kind.title()} {number}"


def context_header(record: dict, trail: str = "") -> str:
    """Build the breadcrumb. ``trail`` is the position inside the unit, e.g.
    '(1)(a)', '(35) "demerger"', 'Table row 3'."""
    parts: list[str] = [record.get("doc_label", "").strip()]

    chapter = record.get("chapter_number", "").strip()
    if chapter:
        m = _CHAPTER_WORD.match(chapter)
        chapter = f"Chapter {m.group(2)}" if m else sentence_case(chapter)
        title = sentence_case(record.get("chapter_title", "").strip())
        parts.append(f"{chapter}: {title}" if title else chapter)

    part_title = record.get("part_title", "").strip()
    if part_title:
        number = record.get("part_number", "").strip()
        label = f"Part {number}" if number else "Part"
        parts.append(f"{label}: {sentence_case(part_title)}")

    sub_title = record.get("sub_part_title", "").strip()
    if sub_title:
        letter = record.get("sub_part_letter", "").strip()
        sub_title = sentence_case(sub_title)
        parts.append(f"{letter}.—{sub_title}" if letter else sub_title)

    unit = unit_label(record)
    heading = sentence_case(record.get("heading", "").strip()).rstrip(".")
    parts.append(f"{unit}: {heading}" if heading else unit)

    see = record.get("see_section", "").strip()
    if see:
        parts[-1] += f" [see {see}]"
    if only_for := ONLY_FOR.get(parent_id(record)):
        parts[-1] += f" ({only_for})"

    if trail:
        parts.append(trail)

    return ARROW.join(p for p in parts if p)
