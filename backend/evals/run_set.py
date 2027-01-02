#!/usr/bin/env python
"""Run today's app on one question file and score it.

    uv run python evals/run_set.py land_power --label before --runs 2
    uv run python evals/run_set.py forum_sealed --label final      # once, at the end

Answers are saved under the label, so a stopped run continues and nothing is asked
twice. Use a new label after any change to the app.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from run_eval import squash  # noqa: E402
from run_fresh import Paced  # noqa: E402
from run_prompts import PER_MINUTE, points_made  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402

DECLINED = ("not_covered", "advice")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="a file in evals/, without .jsonl")
    parser.add_argument("--label", required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--only", nargs="+", help="these question ids")
    args = parser.parse_args()
    sealed = ROOT / "data/answers"
    if args.name == "forum_sealed":
        if args.runs != 1 or any(p.name != f"set_forum_sealed_{args.label}.jsonl"
                                 for p in sealed.glob("set_forum_sealed_*.jsonl")):
            raise SystemExit("the sealed questions are for one run only")

    questions = [json.loads(line) for line in (ROOT / f"evals/{args.name}.jsonl").open(encoding="utf-8")]
    questions = [q for q in questions if not args.only or q["id"] in args.only]
    path = sealed / f"set_{args.name}_{args.label}.jsonl"
    done = {}
    if path.exists():
        done = {(r["run"], r["id"]): r for r in map(json.loads, path.open(encoding="utf-8"))}
    app = Pipeline.from_settings(Settings.from_env())
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)
    app.writer, app.checker = Paced(app.writer, pace), Paced(app.checker, pace)
    lock, failed = Lock(), []

    def ask(job) -> None:
        run, q = job
        try:
            kept = within_budget(app.retriever.invoke(q["question"]), app.context_tokens)
            sent = [*kept, *app.extras(q["question"], kept)]
            row = {"id": q["id"], "run": run, "sent": [d.metadata["chunk_id"] for d in sent],
                   "found": q["expect_refusal"] or any(
                       squash(q["answer_contains"]) in squash(d.metadata["text"]) for d in sent),
                   **app.answer(q["question"]).model_dump()}
        except Exception as error:
            failed.append(f"{q['id']}: {str(error)[:200]}")
            return
        with lock, path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[run, q["id"]] = row

    started = time.time()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(ask, [(run, q) for run in range(1, args.runs + 1) for q in questions
                            if (run, q["id"]) not in done]))

    groups = defaultdict(list)
    for run in range(1, args.runs + 1):
        for q in questions:
            if a := done.get((run, q["id"])):
                made = [] if q["expect_refusal"] else points_made(q["key_points"], a["claims"])
                groups["refuse" if q["expect_refusal"] else q.get("group", "questions")].append((q, a, made))
    for name, rows in groups.items():
        for q, a, made in rows:
            print(f"\n{q['id']} [{a['run']}] {a['status']}{'' if a['found'] else '  LAW NOT FOUND'}"
                  f"  wants {q.get('expect_record') or 'REFUSE'}: {q['question']}")
            for c in a["claims"]:
                print(f"  - {c['text']}  <{'; '.join(x['label'].split(', Income')[0] for x in c['citations'])}>")
            for r in [*a["first_try"][:1], *a["removed"]]:
                print(f"  x {r['text'][:160]}  <{r['reason'][:160]}>")
            for p, ok in zip(q.get("key_points", []), made):
                if not ok:
                    print(f"  MISSED: {p['point']}")
    print(f"\n{args.name}, {args.label}, {time.time() - started:.0f}s")
    for name, rows in groups.items():
        if name == "refuse":
            print(f"  refuse: {sum(a['status'] in DECLINED for _, a, _ in rows)}/{len(rows)} refused")
            continue
        cited = sum(bool({q["expect_record"], *q.get("also_right", [])} & {
            c["parent_id"] for claim in a["claims"] for c in claim["citations"]}) for q, a, _ in rows)
        print(f"  {name}: law found {sum(a['found'] for _, a, _ in rows)}/{len(rows)}, "
              f"{dict(Counter(a['status'] for _, a, _ in rows))}, right section cited {cited}/{len(rows)}, "
              f"key points {sum(map(sum, (m for *_, m in rows)))}/{sum(len(m) for *_, m in rows)}, "
              f"complete {sum(all(m) for *_, m in rows)}/{len(rows)}")
    if failed:
        print(f"{len(failed)} not done; run again. First: {failed[0]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
