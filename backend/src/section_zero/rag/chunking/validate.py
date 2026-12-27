"""Checks that fail the build, and the report that goes with it.

The point of a structure-aware chunker is that it never loses or duplicates
legal text. These checks make that claim testable instead of hopeful, so a
regression in a regex shows up as a failed build rather than as a wrong answer
months later.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

from .models import FALLBACK, TABLE_NOTE, TABLE_ROW, Chunk

UNIT_PREFIX = re.compile(r"^\[?\d+[A-Z]*\s*\.\s*")


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def check(
    records: list[dict], chunks: list[Chunk], limit: int
) -> tuple[list[str], dict[str, object]]:
    """Return (failures, report). A non-empty failure list fails the build."""
    failures: list[str] = []

    ids = [c.chunk_id for c in chunks]
    dupes = sorted({i for i, n in Counter(ids).items() if n > 1})
    if dupes:
        failures.append(f"{len(dupes)} duplicate chunk_id(s): {dupes[:5]}")

    empty = [c.chunk_id for c in chunks if not c.text.strip()]
    if empty:
        failures.append(f"{len(empty)} empty chunk(s): {empty[:5]}")

    oversize = [(c.chunk_id, c.n_tokens) for c in chunks if c.n_tokens > limit]
    if oversize:
        failures.append(
            f"{len(oversize)} chunk(s) over the {limit}-token limit: {oversize[:5]}"
        )

    by_parent: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_parent.setdefault(c.parent_id, []).append(c)

    missing_records = [
        f"{r['doc']}:{r['number']}"
        for r in records
        if not any(c.parent_id.endswith(f":{r['number']}") for c in by_parent.get(_pid(r), []))
        and not by_parent.get(_pid(r))
    ]
    if missing_records:
        failures.append(
            f"{len(missing_records)} record(s) produced no chunks: {missing_records[:5]}"
        )

    dropped = _dropped_lines(records, by_parent)
    if dropped:
        failures.append(
            f"{len(dropped)} source line(s) missing from the chunks, e.g. {dropped[:3]}"
        )

    sizes = sorted(c.n_tokens for c in chunks)
    report: dict[str, object] = {
        "records": len(records),
        "chunks": len(chunks),
        "by_type": dict(Counter(c.chunk_type for c in chunks).most_common()),
        "by_doc": dict(Counter(c.doc for c in chunks).most_common()),
        "tokens": {
            "min": sizes[0] if sizes else 0,
            "p50": statistics.median(sizes) if sizes else 0,
            "p90": sizes[int(0.9 * (len(sizes) - 1))] if sizes else 0,
            "max": sizes[-1] if sizes else 0,
            "mean": round(statistics.mean(sizes), 1) if sizes else 0,
        },
        "tiny_chunks": [(c.chunk_id, c.n_tokens) for c in chunks if c.n_tokens < 30],
        "largest": [
            (c.chunk_id, c.n_tokens)
            for c in sorted(chunks, key=lambda c: -c.n_tokens)[:10]
        ],
        "chunks_per_record": {
            "max": max((len(v) for v in by_parent.values()), default=0),
            "mean": round(len(chunks) / max(1, len(records)), 2),
        },
    }
    return failures, report


def _pid(record: dict) -> str:
    from .headers import parent_id

    return parent_id(record)


def _dropped_lines(
    records: list[dict], by_parent: dict[str, list[Chunk]]
) -> list[str]:
    """Every non-empty source line must appear in at least one chunk.

    Compared with whitespace removed, because the splitters re-join lines. The
    first line of a unit is also tried without its "206. " prefix, which
    strip_unit_prefix removes so that the first sub-section marker starts a line.
    """
    missing: list[str] = []
    for record in records:
        chunks = by_parent.get(_pid(record), [])
        if not chunks:
            continue
        haystack = _squash(" ".join(c.text for c in chunks))

        # Rate tables: parse_rate_tables.py proved the rows match the text, so
        # check that each asset sits in one chunk with its rate and headings.
        # The baseline build cuts by size and ignores rows, so it is exempt.
        if record.get("rate_rows") and any(c.chunk_type != FALLBACK for c in chunks):
            for row in record["rate_rows"]:
                needed = [f"{row['text']} — {row['rate']}", *row["under"]]
                if not any(all(n in c.text for n in needed) for c in chunks):
                    missing.append(f"{_pid(record)}: {row['path']} is not with its rate and headings")
            if _squash(record.get("rate_notes") or "") not in haystack:
                missing.append(f"{_pid(record)}: notes below the rate table")
            continue

        # A record split by table row has one source line per *table*, which
        # deliberately becomes many chunks, so no single chunk holds that line
        # whole. Those records are covered by the exact losslessness proof in
        # tables.py; here only check that no text went missing on net.
        if any(c.chunk_type in (TABLE_ROW, TABLE_NOTE) for c in chunks):
            if len(haystack) < len(_squash(record["text"])):
                missing.append(
                    f"{_pid(record)}: table split lost "
                    f"{len(_squash(record['text'])) - len(haystack)} characters"
                )
            continue

        for i, line in enumerate(record["text"].split("\n")):
            needle = _squash(line)
            if not needle or needle in haystack:
                continue
            if i == 0 and _squash(UNIT_PREFIX.sub("", line)) in haystack:
                continue
            missing.append(f"{_pid(record)} line {i + 1}: {line[:60]!r}")
            break
    return missing


def format_report(report: dict[str, object], failures: list[str], limit: int) -> str:
    tok = report["tokens"]
    lines = [
        "=== Chunking report ===",
        f"records: {report['records']}   chunks: {report['chunks']}   "
        f"({report['chunks_per_record']['mean']} per record, max "
        f"{report['chunks_per_record']['max']})",
        f"limit: {limit} tokens   tokens: min {tok['min']}  p50 {tok['p50']}  "
        f"p90 {tok['p90']}  max {tok['max']}  mean {tok['mean']}",
        "",
        "by chunk_type:",
    ]
    total = max(1, int(report["chunks"]))
    for name, n in report["by_type"].items():
        lines.append(f"  {name:12s} {n:6d}  {n / total:6.1%}")
    lines.append("")
    lines.append("by doc: " + "  ".join(f"{k}={v}" for k, v in report["by_doc"].items()))

    tiny = report["tiny_chunks"]
    lines.append("")
    lines.append(f"chunks under 30 tokens: {len(tiny)}")
    for cid, n in tiny[:10]:
        lines.append(f"  {n:4d}  {cid}")

    lines.append("")
    lines.append("10 largest chunks:")
    for cid, n in report["largest"]:
        lines.append(f"  {n:4d}  {cid}")

    lines.append("")
    if failures:
        lines.append("FAILED:")
        lines.extend(f"  - {f}" for f in failures)
    else:
        lines.append("All checks passed.")
    return "\n".join(lines)
