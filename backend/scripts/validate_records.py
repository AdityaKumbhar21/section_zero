"""Check parsed records against the record contract.

    uv run python scripts/validate_records.py
    uv run python scripts/validate_records.py data/parsed/act_2025.jsonl

Checks each record's shape, then compares it with the source PDF so that a
number the parser dropped is reported. Any parser feeding this pipeline must pass this check. Exits 1 on a problem, so
a new source cannot be added to the corpus without meeting the contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.rag.ingestion.check_source import check_against_pdf  # noqa: E402
from section_zero.schemas.record import check_records, summarise  # noqa: E402

DEFAULTS = ["data/parsed/act_2025.jsonl", "data/parsed/rules_2026.jsonl"]

# Counts that have been checked against the official source and must not drift.
EXPECTED = {
    "act_2025.jsonl": {"section": 537, "schedule": 16},
    "rules_2026.jsonl": {"rule": 334, "appendix": 2},
}

# Depreciation rates read from each appendix, checked by eye on 2026-12-27.
EXPECTED_RATES = {"rules_2026.jsonl": {"Appendix I": 138, "Appendix II": 38}}

# The official PDF each file was parsed from.
SOURCES = {
    "act_2025.jsonl": "Income-tax-Act-2025*.pdf",
    "rules_2026.jsonl": "Income-tax-Rules-2026*.pdf",
}
RAW = Path("data/raw")


def rate_problems(name: str, records: list[dict]) -> list[str]:
    """Report an appendix whose rate table was refused or changed size. Refusing
    is safe but silent, and would put the rates back out of reach of search."""
    counts = {r["number"]: len(r.get("rate_rows") or []) for r in records}
    return [
        f"{number}: expected {want} rate rows, found {counts.get(number, 0)}"
        for number, want in EXPECTED_RATES.get(name, {}).items()
        if counts.get(number, 0) != want
    ]


def source_problems(name: str, records: list[dict]) -> list[str]:
    """Compare records with their PDF. Not having exactly one matching PDF is a
    problem, not a skip: an unchecked file must never read as a passing one."""
    if name not in SOURCES:
        return [f"no source PDF registered for {name}; add it to SOURCES"]
    found = sorted(RAW.glob(SOURCES[name]))
    if len(found) != 1:
        return [f"expected one PDF matching {RAW / SOURCES[name]}, found {len(found)}"]
    import pymupdf

    with pymupdf.open(found[0]) as pdf:
        return check_against_pdf(records, pdf)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", default=DEFAULTS)
    args = ap.parse_args(argv)

    failed = False
    for path in [Path(p) for p in args.paths]:
        if not path.exists():
            print(f"{path}: missing")
            failed = True
            continue
        records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        problems = check_records(records, expected=EXPECTED.get(path.name))
        problems += rate_problems(path.name, records)
        problems += source_problems(path.name, records)
        print(f"=== {path} ===")
        print(f"  {summarise(records)}")
        if problems:
            failed = True
            for problem in problems:
                print(f"  FAIL: {problem}")
        else:
            print("  contract OK, numbers match the PDF")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
