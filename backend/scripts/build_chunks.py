"""Build chunks from the parsed records.

    uv run python scripts/build_chunks.py
    uv run python scripts/build_chunks.py --limit 700 --tokenizer tiktoken

Reads data/parsed/*.jsonl, writes data/chunks/chunks.jsonl, and fails (exit 1)
if any validation check fails, so a broken chunker cannot quietly feed the index.

The four arms of the chunking experiment, each to its own file:

    --strategy baseline --no-headers --overlap 100 --out data/chunks/arm1_baseline.jsonl
    --strategy structural --no-headers            --out data/chunks/arm2_structural.jsonl
    --strategy structural                         --out data/chunks/arm3_headers.jsonl

Arm 4 (hybrid search + reranker) is a retrieval change, not a chunking one, and
runs on arm 3's chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.rag.chunking.router import route_all          # noqa: E402
from section_zero.rag.chunking.tokenizers import get_counter    # noqa: E402
from section_zero.rag.chunking.validate import check, format_report  # noqa: E402

PARSED = Path("data/parsed")
OUT = Path("data/chunks/chunks.jsonl")
DOCS = ("act_2025", "rules_2026")


def load_records(docs: tuple[str, ...]) -> list[dict]:
    records: list[dict] = []
    for doc in docs:
        path = PARSED / f"{doc}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path} -- run the ingestion parsers first")
        with path.open(encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=700, help="max tokens per chunk")
    ap.add_argument(
        "--tokenizer",
        default="tiktoken",
        choices=("tiktoken", "words", "chars"),
        help="how chunk size is measured",
    )
    ap.add_argument(
        "--strategy",
        default="structural",
        choices=("structural", "baseline"),
        help="structural routing, or the fixed-size control arm",
    )
    ap.add_argument(
        "--no-headers",
        action="store_true",
        help="do not prepend the context header to the embedded text",
    )
    ap.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="token overlap for the recursive splitter (structural chunks repeat "
             "their lead-in instead, so this only affects baseline and fallback cuts)",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--docs", nargs="*", default=list(DOCS))
    args = ap.parse_args(argv)

    count = get_counter(args.tokenizer)
    records = load_records(tuple(args.docs))
    chunks = route_all(
        records,
        args.limit,
        count,
        strategy=args.strategy,
        with_headers=not args.no_headers,
        overlap=args.overlap,
    )

    failures, report = check(records, chunks, args.limit)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    print(f"wrote {len(chunks)} chunks to {args.out}")
    print(
        f"config: strategy={args.strategy}  headers={not args.no_headers}  "
        f"limit={args.limit}  tokenizer={args.tokenizer}  overlap={args.overlap}"
    )
    print()
    print(format_report(report, failures, args.limit))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
