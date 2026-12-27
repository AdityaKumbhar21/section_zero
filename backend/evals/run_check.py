#!/usr/bin/env python
"""Score the meaning check: does it catch false statements and keep true ones?

    uv run python evals/run_check.py --split train

evals/claims.jsonl holds true statements from real answers, and false versions of
them carrying the same genuine quotes, so only the meaning differs. Verdicts are
saved in data/answers/, so a stopped run continues where it was.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from run_answers import with_retries  # noqa: E402
from run_eval import build_retrievers  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.citations.check import is_in, label  # noqa: E402
from section_zero.rag.citations.meaning import SYSTEM, Verdict, judge  # noqa: E402
from section_zero.rag.generation.gemini import build_checker  # noqa: E402
from section_zero.rag.generation.names import PATH as NAMES_PATH  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402
from section_zero.schemas.answer import Citation, Claim  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "holdout"), default="train")
    parser.add_argument("--thinking", choices=("minimal", "low", "medium", "high"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.thinking:
        settings = replace(settings, check_thinking=args.thinking)
    checker = build_checker(settings)
    chunks = {d.metadata["chunk_id"]: d for d in load_documents(settings.chunks_path)}

    where = argparse.Namespace(collection=None, qdrant_url=None)
    search = dict(build_retrievers(["hybrid"], list(chunks.values()), where))["hybrid"]

    groups = defaultdict(list)
    for row in map(json.loads, (ROOT / "evals/claims.jsonl").open(encoding="utf-8")):
        for q in row["quotes"]:
            if not is_in(q["quote"], chunks[q["chunk_id"]].page_content):
                raise SystemExit(f"not in the law any more: {q['quote'][:80]}")
        if row["split"] == args.split:
            groups[row["group"]].append(row)

    def claim(row: dict) -> Claim:
        return Claim(text=row["text"], citations=[
            Citation(label=label(chunks[q["chunk_id"]].metadata), quote=q["quote"],
                     chunk_id=q["chunk_id"], parent_id="", source_url="", pdf_pages=[])
            for q in row["quotes"]])

    version = hashlib.sha256(("whole cited sections" + SYSTEM + NAMES_PATH.read_text(encoding="utf-8")
                              + (ROOT / "evals/claims.jsonl").read_text()).encode())
    path = Path(f"data/answers/check_{settings.check_model}_{settings.check_thinking}"
                f"_{version.hexdigest()[:8]}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {}
    if path.exists():
        saved = {r["group"]: r["verdicts"] for r in map(json.loads, path.open(encoding="utf-8"))}

    def run(rows: list[dict]) -> list:
        group = rows[0]["group"]
        if group in saved:
            return list(zip(rows, map(Verdict.model_validate, saved[group])))
        # As in the app: the cited chunks, plus what search found for the question.
        found = within_budget(search.invoke(rows[0]["question"]), settings.context_tokens)
        sources = list({d.metadata["chunk_id"]: d for d in [
            *(chunks[q["chunk_id"]] for r in rows for q in r["quotes"]), *found]}.values())
        verdicts, _ = with_retries(
            lambda: judge(checker, rows[0]["question"], [claim(r) for r in rows], sources))
        line = json.dumps({"group": group, "verdicts": [v.model_dump() for v in verdicts]})
        with path.open("a", encoding="utf-8") as out:
            out.write(line + "\n")
        return list(zip(rows, verdicts))

    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        results = [pair for group in pool.map(run, groups.values()) for pair in group]

    true = [(r, v) for r, v in results if r["ok"]]
    false = [(r, v) for r, v in results if not r["ok"]]
    missed = [(r, v) for r, v in false if v.verdict == "supported"]
    alarms = [(r, v) for r, v in true if v.verdict != "supported"]
    print(f"{settings.check_model}, thinking {settings.check_thinking}, {args.split}, "
          f"{len(groups)} requests, {time.time() - started:.0f}s")
    print(f"false statements caught: {len(false) - len(missed)}/{len(false)}")
    print(f"true statements kept:    {len(true) - len(alarms)}/{len(true)}")
    for name, rows in (("MISSED", missed), ("FALSE ALARM", alarms)):
        for r, v in rows:
            print(f"\n{name} [{v.verdict}] {r['question']}\n  {r['text']}\n  why: {v.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
