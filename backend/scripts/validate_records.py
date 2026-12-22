"""Check parsed records against the record contract.

    uv run python scripts/validate_records.py
    uv run python scripts/validate_records.py data/parsed/act_2025.jsonl

Any parser feeding this pipeline must pass this check. Exits 1 on a problem, so
a new source cannot be added to the corpus without meeting the contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.schemas.record import check_records, summarise  # noqa: E402

DEFAULTS = ["data/parsed/act_2025.jsonl", "data/parsed/rules_2026.jsonl"]

# Counts that have been checked against the official source and must not drift.
EXPECTED = {
    "act_2025.jsonl": {"section": 537, "schedule": 16},
    "rules_2026.jsonl": {"rule": 334, "appendix": 2},
}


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
        print(f"=== {path} ===")
        print(f"  {summarise(records)}")
        if problems:
            failed = True
            for problem in problems:
                print(f"  FAIL: {problem}")
        else:
            print("  contract OK")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
