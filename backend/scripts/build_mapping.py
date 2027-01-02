#!/usr/bin/env python
"""Build data/mappings/sections.csv: old 1961 Act sections and where they are now.

    uv run python scripts/build_mapping.py

Source: ICAI's free September 2025 booklet, in data/raw/. It is older than the Finance
Act, 2026, so the changes that Act made are listed here, each checked in our own copy
of the 2025 Act. Exits 1 if any pair points to law that is not there.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from section_zero.rag.ingestion.parse_mapping import Pair, parse  # noqa: E402

BOOKLET = ROOT / "data/raw/88381dtc-aps2500.pdf"
ACT = ROOT / "data/parsed/act_2025.jsonl"
OUT = ROOT / "data/mappings/sections.csv"

# Pairs the Finance Act, 2026 made wrong.
GONE = {
    ("271AAC", "section 443"): "443 was omitted",
    ("271B", "section 446"): "446 is now the crypto statement penalty",
    ("271BA", "section 447"): "447 was omitted",
    ("80P", "section 150"): "150 is now about federal co-operatives",
    ("12AC", "section 351"): "mergers moved to 354A",
    ("12AC", "section 352"): "mergers moved to 354A",
}
# Pairs it added: (old, new, row of a schedule).
ADDED = {
    ("12AC", "section 354A", ""): "inserted: merger of non-profit organisations",
    ("271B", "section 428", ""): "accounts not audited is now a fee in 428(c)",
    ("271BA", "section 428", ""): "the section 172 report is now a fee in 428",
    ("271FA", "section 427", ""): "a late transaction statement is now a fee in 427(3)",
    ("10(37A)", "Schedule III", "38D"): "row inserted: land pooling scheme",
}


def problems(pairs: list[Pair], listed: set[str], records: dict[str, dict]) -> list[str]:
    """Everything that would make the table unsafe to use."""
    found = [f"{p.old} -> {p.new}: not in our Act" for p in pairs if p.new not in records]
    found += [f"{p.old} -> {p.new}: that section was omitted" for p in pairs
              if p.new in records and re.fullmatch(r"\W*\w*\W*\[\*+\]\W*", records[p.new]["text"].strip())]
    for p in pairs:
        if p.row and p.new in records and not re.search(rf"(?m)(?:^|\s){p.row}\.?(?:\s|$)",
                                                       records[p.new]["text"]):
            found.append(f"{p.old} -> {p.new} row {p.row}: no such row")
    for name, record in records.items():
        number = name.removeprefix("section ")
        if number not in listed and "Act No. 4 of 2026" not in str(record.get("footnotes")):
            found.append(f"{name}: not in the booklet's table, and not new in 2026")
    return found


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    records = {}
    for r in map(json.loads, ACT.open(encoding="utf-8")):
        records[r["number"] if r["kind"] == "schedule" else f"section {r['number']}"] = r
    read, odd, listed = parse(BOOKLET)
    unused = [k for k in GONE if k not in {(p.old, p.new) for p in read}]
    pairs = [p for p in read if (p.old, p.new) not in GONE]
    pairs += [Pair(old, new, row, 0) for old, new, row in ADDED]
    bad = problems(pairs, listed, records) + [f"{k}: correction no longer applies" for k in unused]
    for line in odd:
        print("not read:", line)
    places: dict[str, set[str]] = {}
    for p in pairs:
        places.setdefault(p.old, set()).add(p.new)
    print(f"{len(pairs)} pairs, {len(places)} old sections, "
          f"{sum(len(v) > 1 for v in places.values())} of them went to several places")
    for line in bad:
        print("PROBLEM", line)
    if bad:
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["old", "new", "row", "source"])
        for p in pairs:
            why = ADDED.get((p.old, p.new, p.row))
            writer.writerow([p.old, p.new, p.row,
                             f"Finance Act 2026: {why}" if why else f"ICAI booklet p{p.page}"])
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
