#!/usr/bin/env python
"""List which provisions mention which others.

    uv run python scripts/build_links.py

Reads the parsed records and writes data/parsed/links.jsonl, one link per line.
Needs no key and no network. Run it again after a re-parse.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.rag.ingestion.parse_links import build_links  # noqa: E402

PARSED = Path("data/parsed")
OUT = PARSED / "links.jsonl"


def main() -> int:
    records = [
        json.loads(line)
        for name in ("act_2025", "rules_2026")
        for line in (PARSED / f"{name}.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    links, unmatched = build_links(records)
    OUT.write_text(
        "".join(json.dumps(link, ensure_ascii=False) + "\n" for link in links), encoding="utf-8"
    )

    named = {(link["from"], link["to"]) for link in links if not link["in_range"]}
    implied = {(link["from"], link["to"]) for link in links} - named
    linked = {end for pair in named for end in pair}
    print(f"wrote {len(links)} links to {OUT}")
    print(f"  {len(named)} pairs of provisions named outright, {len(implied)} more only inside a range")
    print(f"  {len(linked)} of {len(records)} provisions have at least one named link")
    print("  most mentioned:", Counter(target for _, target in named).most_common(5))
    print(f"  {len(unmatched)} mentions match no provision of ours:")
    for link in unmatched:
        print(f"    {link['from']}: {link['mention'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
