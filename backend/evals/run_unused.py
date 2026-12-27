#!/usr/bin/env python
"""Run the app on training questions it has never answered, to study its failures.

    uv run python evals/run_unused.py --name frozen            # 80 questions
    uv run python evals/run_unused.py --name frozen --show     # print the failures

This is for finding causes, not for a score to quote. The sample is random and the
same every time, so a change can be compared with --name something-else.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from run_answers import choose, choose_unseen, group, right_provisions  # noqa: E402
from run_eval import pieces, squash  # noqa: E402
from run_fresh import Paced  # noqa: E402
from run_prompts import PER_MINUTE  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402

SIZES = {"one place": 50, "two places": 20, "refuse": 10}
DECLINED = ("not_covered", "advice")


def sample() -> list[dict]:
    """Training questions in everyday words that no answer run has used."""
    everything = [json.loads(line) for line in (ROOT / "evals/golden.jsonl").open()]
    seen = {q["id"] for q in choose(everything) + choose_unseen(everything)}
    rng, chosen = random.Random(2026), []
    for name, size in SIZES.items():
        pool = [q for q in everything
                if q["split"] == "train" and q["id"] not in seen and group(q) == name]
        chosen += rng.sample(pool, min(size, len(pool)))
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="which version of the app this is")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--minutes", type=float, default=16, help="start nothing after this")
    args = parser.parse_args()

    questions = sample()
    path = ROOT / f"data/answers/unused_{args.name}.jsonl"
    done = {r["id"]: r for r in map(json.loads, path.open())} if path.exists() else {}
    pipeline = Pipeline.from_settings(Settings.from_env())
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)
    pipeline.writer, pipeline.checker = Paced(pipeline.writer, pace), Paced(pipeline.checker, pace)
    deadline = time.time() + args.minutes * 60

    def ask(q: dict) -> dict:
        if time.time() > deadline:
            return {"id": q["id"], "error": "out of time"}
        try:
            answer = pipeline.answer(q["question"]).model_dump()
            kept = within_budget(pipeline.retriever.invoke(q["question"]), pipeline.context_tokens)
            sent = [*kept, *pipeline.extras(q["question"], kept)]
            places = [] if q["expect_refusal"] else [next(
                (n for n, d in enumerate(sent, 1)
                 if squash(p["answer_contains"]) in squash(d.metadata["text"])), None)
                for p in pieces(q)]
            return {"id": q["id"], **answer, "places": places, "sources": len(sent)}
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

    for name in SIZES:
        rows = [(q, done[q["id"]]) for q in questions if group(q) == name and q["id"] in done]
        if name == "refuse":
            print(f"{name:11s} {sum(a['status'] in DECLINED for _, a in rows)}/{len(rows)} refused")
            continue
        print(f"{name:11s} {len(rows)} questions: "
              f"law reached the model {sum(None not in a['places'] for _, a in rows)}, "
              f"answered {sum(a['status'] == 'answered' for _, a in rows)}, "
              f"cites all of it {sum(right_provisions(q, a) for q, a in rows)}, "
              f"wrongly refused with the law there "
              f"{sum(a['status'] in DECLINED and None not in a['places'] for _, a in rows)}, "
              f"withheld {sum(a['status'] == 'unverified' for _, a in rows)}, "
              f"rewritten {sum(bool(a['first_try']) for _, a in rows)}")
    if args.show:
        for q in questions:
            a = done.get(q["id"])
            if not a:
                continue
            bad = (a["status"] == "answered") if q["expect_refusal"] else (
                a["status"] != "answered" or not right_provisions(q, a))
            if bad:
                wants = "REFUSE" if q["expect_refusal"] else [p["expect_record"] for p in pieces(q)]
                print(f"\n{q['id']} [{a['status']}] {q['question']}\n  wants {wants}, "
                      f"in place {a['places']} of {a['sources']}")
                for c in a["claims"]:
                    print(f"  - {c['text'][:300]}  <{'; '.join(x['label'].split(',')[0] for x in c['citations'])}>")
                for r in [*a["first_try"][:1], *a["removed"]]:
                    print(f"  x {r['text'][:200]}  <{r['reason'][:200]}>")
    for row in failed:
        print(f"FAILED {row['id']}: {row['error']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
