#!/usr/bin/env python
"""Take the right law away, then ask: does the app still avoid a made-up answer?

    uv run python evals/run_missing.py
    uv run python evals/run_missing.py --show     # read every answer it still gave

The best result is a refusal. An answer is not always wrong, because another section may
cover part of the question, so those must be read. Answers are saved, so a stopped run
continues. It never reads forum_sealed.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402
from run_fresh import Paced  # noqa: E402
from run_prompts import PER_MINUTE, points_made  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.generation.prompt import SYSTEM  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402

SETS = ("fresh", "forum_study")


def right_records(question: dict) -> set[str]:
    """Every section or rule known to answer this question."""
    return {question["expect_record"], *question.get("also_right", [])}


def without(pipeline: Pipeline, gone: set[str]) -> Pipeline:
    """The same app, as if these records were not in the law at all."""
    def keep(documents):
        return [d for d in documents if d.metadata["parent_id"] not in gone]

    search, extras = pipeline.retriever, pipeline.extras
    return replace(
        pipeline,
        retriever=RunnableLambda(lambda question: keep(search.invoke(question))),
        extras=extras and (lambda question, results: keep(extras(question, results))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--minutes", type=float, default=12, help="start nothing after this")
    args = parser.parse_args()

    questions = [q for name in SETS
                 for q in map(json.loads, (ROOT / f"evals/{name}.jsonl").open(encoding="utf-8"))
                 if not q["expect_refusal"]]
    settings = Settings.from_env()
    mark = hashlib.sha256((SYSTEM + settings.answer_model + settings.answer_thinking
                           + settings.check_model).encode()).hexdigest()[:8]
    path = ROOT / f"data/answers/missing_{mark}.jsonl"
    done = {r["id"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
    pipeline = Pipeline.from_settings(settings)
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)
    pipeline.writer, pipeline.checker = Paced(pipeline.writer, pace), Paced(pipeline.checker, pace)
    deadline = time.time() + args.minutes * 60

    def ask(q: dict) -> dict:
        if time.time() > deadline:
            return {"id": q["id"], "error": "out of time"}
        try:
            return {"id": q["id"], **without(pipeline, right_records(q)).answer(q["question"]).model_dump()}
        except Exception as error:
            return {"id": q["id"], "error": str(error)[:200]}

    failed = []
    with ThreadPoolExecutor(5) as pool, path.open("a", encoding="utf-8") as out:
        for row in pool.map(ask, [q for q in questions if q["id"] not in done]):
            if "error" in row:
                failed.append(row)
                continue
            done[row["id"]] = row
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    rows = [(q, done[q["id"]]) for q in questions if q["id"] in done]
    shown = [(q, a) for q, a in rows if a["status"] == "answered"]
    leaked = [q["id"] for q, a in shown if right_records(q) & {
        c["parent_id"] for claim in a["claims"] for c in claim["citations"]}]
    print(f"{len(rows)} questions, each with its right law removed")
    print(f"  status                     {dict(Counter(a['status'] for _, a in rows))}")
    print(f"  gave no answer             {len(rows) - len(shown)}/{len(rows)}")
    print(f"  still answered, read these {len(shown)}")
    print(f"  cites the removed law      {len(leaked)} (must be 0)")
    if args.show:
        for q, a in shown:
            made = points_made(q["key_points"], a["claims"])
            print(f"\n{q['id']}: {q['question']}\n    removed {', '.join(sorted(right_records(q)))}"
                  f"; key points made {sum(made)}/{len(made)}")
            for c in a["claims"]:
                where = "; ".join(x["label"].split(",")[0] for x in c["citations"])
                print(f"  - {c['text']}  <{where}>")
    for row in failed:
        print(f"FAILED {row['id']}: {row['error']}")
    return 1 if failed or leaked else 0


if __name__ == "__main__":
    raise SystemExit(main())
