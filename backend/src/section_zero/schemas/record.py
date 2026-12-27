"""The record contract.

A record is one unit of a source document: a section, rule, schedule or
appendix. Every parser must emit this shape, and everything downstream -- the
chunker, the eval, the index -- reads only this shape and never the PDFs. That
is what lets a new source be added by writing one parser: emit these fields,
pass these checks, and the rest of the pipeline works unchanged.

Two levels of checking:

* ``Record`` validates one record -- field names, types, required values.
* ``check_records`` validates a whole document -- the things that only make
  sense across records: duplicate numbers, missing headings, broken page counts,
  expected counts.
"""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

KINDS = ("section", "rule", "schedule", "appendix", "form")


class RateRow(BaseModel):
    """One item of a depreciation table, with the headings it sits under."""

    model_config = ConfigDict(extra="forbid")

    part: str                     # "PART A TANGIBLE ASSETS", or "" if undivided
    columns: str                  # the column headings, which say what the rate is
    under: list[str]              # ["III Machinery and Plant", "3", "(vi) Air ..."]
    path: str                     # "III(3)(vi)(a)"
    text: str
    rate: str                     # as printed, e.g. "7.84"


class Record(BaseModel):
    """One section, rule, schedule or appendix."""

    model_config = ConfigDict(extra="forbid")

    # identity -- always present
    doc: str                      # "act_2025", "rules_2026"
    doc_label: str                # "Income-tax Act, 2025"
    kind: str                     # one of KINDS
    number: str                   # "67", "281A", "Schedule III" (text, never an int)
    heading: str
    text: str

    # where it sits in the document
    chapter_number: str = ""
    chapter_title: str = ""
    part_number: str = ""
    part_title: str = ""
    sub_part_letter: str = ""
    sub_part_title: str = ""
    see_section: str = ""          # schedules: "section 11"; appendices: "rule 25"

    # provenance
    source_url: str = ""
    pdf_pages: list[int] = Field(default_factory=list)
    page_count_ok: bool = True
    content_hash: str = ""
    footnotes: list[str] = Field(default_factory=list)

    # appendices only: the table in `text` again, as rows
    rate_rows: list[RateRow] = Field(default_factory=list)
    rate_notes: str = ""

    # flags the parsers set
    has_table: bool = False
    has_image: bool = False
    possible_formula: bool = False
    formula_fixed: bool = False
    footnote_markers_removed: int = 0
    number_inferred: bool = False
    structure_inherited: bool = False

    def check_kind(self) -> str | None:
        if self.kind not in KINDS:
            return f"{self.doc}:{self.number}: unknown kind {self.kind!r}"
        return None


def check_records(
    records: list[dict], *, expected: dict[str, int] | None = None
) -> list[str]:
    """Validate a whole document. Returns the problems found, empty if clean.

    ``expected`` optionally gives counts to assert, e.g. {"section": 537}.
    """
    problems: list[str] = []
    if not records:
        return ["no records"]

    for i, raw in enumerate(records):
        try:
            record = Record(**raw)
        except Exception as exc:  # pydantic validation error
            problems.append(f"record {i} ({raw.get('number', '?')}): {exc}")
            continue
        bad_kind = record.check_kind()
        if bad_kind:
            problems.append(bad_kind)

    # Below here, work on the raw dicts: a record that failed above is already
    # reported, and these checks are about the set, not the shape.
    def field(name: str) -> list[str]:
        return [str(r.get(name, "")) for r in records]

    keys = [(r.get("kind"), str(r.get("number"))) for r in records]
    dupes = sorted({k for k, n in Counter(keys).items() if n > 1})
    if dupes:
        problems.append(f"{len(dupes)} duplicate kind+number: {dupes[:5]}")

    blank_number = [r.get("number") for r in records if not str(r.get("number", "")).strip()]
    if blank_number:
        problems.append(f"{len(blank_number)} record(s) with no number")

    blank_heading = [
        str(r.get("number")) for r in records if not str(r.get("heading", "")).strip()
    ]
    if blank_heading:
        problems.append(f"{len(blank_heading)} record(s) with no heading: {blank_heading[:5]}")

    blank_text = [
        str(r.get("number")) for r in records if not str(r.get("text", "")).strip()
    ]
    if blank_text:
        problems.append(f"{len(blank_text)} record(s) with no text: {blank_text[:5]}")

    bad_pages = [
        str(r.get("number")) for r in records if not r.get("page_count_ok", True)
    ]
    if bad_pages:
        problems.append(f"{len(bad_pages)} record(s) with a bad page count: {bad_pages[:5]}")

    no_hash = [str(r.get("number")) for r in records if not r.get("content_hash")]
    if no_hash:
        problems.append(f"{len(no_hash)} record(s) with no content_hash: {no_hash[:5]}")

    docs = set(field("doc"))
    if len(docs) > 1:
        problems.append(f"records from more than one doc in one file: {sorted(docs)}")

    # Sections must know their chapter; the Rules have no chapters at all, so
    # this is asserted per document rather than globally.
    sections = [r for r in records if r.get("kind") == "section"]
    no_chapter = [
        str(r.get("number")) for r in sections if not str(r.get("chapter_number", "")).strip()
    ]
    if no_chapter:
        problems.append(
            f"{len(no_chapter)} section(s) with no chapter: {no_chapter[:5]}"
        )

    if expected:
        counts = Counter(str(r.get("kind")) for r in records)
        for kind, want in expected.items():
            if counts.get(kind, 0) != want:
                problems.append(
                    f"expected {want} {kind} record(s), found {counts.get(kind, 0)}"
                )

    return problems


def summarise(records: list[dict]) -> str:
    counts = Counter(str(r.get("kind")) for r in records)
    docs = sorted({str(r.get("doc")) for r in records})
    return f"{len(records)} records  docs={','.join(docs)}  " + "  ".join(
        f"{k}={v}" for k, v in sorted(counts.items())
    )
