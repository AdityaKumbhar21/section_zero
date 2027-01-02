#!/usr/bin/env python
"""Does the old-to-new section table help questions that name old sections?

    uv run python evals/run_old_numbers.py
    uv run python evals/run_old_numbers.py --show     # also print every answer

Runs the app with the table and without it, in turns, on old_numbers.jsonl. Also shows
that no older question without an old number is sent anything different. Answers are
saved, so a stopped run continues.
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
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from run_eval import squash  # noqa: E402
from run_fresh import Paced  # noqa: E402
from run_prompts import PER_MINUTE, points_made  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.generation.prompt import SYSTEM  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval import extras, old_sections  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402

VERSIONS = ("without", "with")
OLDER = ("golden", "fresh", "forum", "forum_study")
DECLINED = ("not_covered", "advice")


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / f"evals/{name}.jsonl").open(encoding="utf-8")]


def without_table(pipeline: Pipeline) -> Pipeline:
    """The same app as it was before the table."""
    bare = extras.Extras.__new__(extras.Extras)
    bare.__dict__.update({**pipeline.extras.__dict__, "old": None})
    return replace(pipeline, extras=bare, old=None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=25, help="start nothing after this")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    questions, settings = load("old_numbers"), Settings.from_env()
    app = Pipeline.from_settings(settings)
    touched = []
    for q in (q for name in OLDER for q in load(name) if app.old.find(q["question"])):
        kept = within_budget(app.retriever.invoke(q["question"]), app.context_tokens)
        if app.extras(q["question"], kept) != without_table(app).extras(q["question"], kept):
            touched.append(q["id"])
    print(f"older questions sent something different: {len(touched)}: {', '.join(touched)}")

    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)
    app.writer, app.checker = Paced(app.writer, pace), Paced(app.checker, pace)
    apps = {"with": app, "without": without_table(app)}

    # The table's own code is part of the version, so changing it asks again.
    code = "".join(Path(m.__file__).read_text(encoding="utf-8") for m in (extras, old_sections))
    paths, done = {}, {}
    for name in VERSIONS:
        text = SYSTEM + settings.answer_model + settings.answer_thinking + settings.check_model
        mark = hashlib.sha256((text + (code if name == "with" else "")).encode()).hexdigest()[:8]
        paths[name] = ROOT / f"data/answers/old_{name}_{mark}.jsonl"
        if paths[name].exists():
            for row in map(json.loads, paths[name].open(encoding="utf-8")):
                done[name, row["run"], row["id"]] = row

    stop, lock, failed = [time.time() + args.minutes * 60], Lock(), []

    def ask(job) -> None:
        name, run, q = job
        if time.time() > stop[0]:
            failed.append(f"{name} {run} {q['id']}: not started")
            return
        try:
            p = apps[name]
            kept = within_budget(p.retriever.invoke(q["question"]), p.context_tokens)
            sent = [*kept, *p.extras(q["question"], kept)]
            row = {"id": q["id"], "run": run, "sent": [d.metadata["chunk_id"] for d in sent],
                   "found": q["expect_refusal"] or any(
                       squash(q["answer_contains"]) in squash(d.metadata["text"]) for d in sent),
                   **p.answer(q["question"]).model_dump()}
        except Exception as error:
            failed.append(f"{name} {run} {q['id']}: {str(error)[:200]}")
            if "PerDay" in str(error):
                stop[0] = 0
            return
        with lock, paths[name].open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[name, run, q["id"]] = row

    jobs = [(name, run, q) for run in range(1, args.runs + 1) for q in questions
            for name in VERSIONS if (name, run, q["id"]) not in done]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(ask, jobs))

    shared = [(run, q) for run in range(1, args.runs + 1) for q in questions
              if all((v, run, q["id"]) in done for v in VERSIONS)]
    for name in VERSIONS:
        rows = [(q, done[name, run, q["id"]]) for run, q in shared]
        real = [(q, a) for q, a in rows if not q["expect_refusal"]]
        said_no = [a["status"] in DECLINED for q, a in rows if q["expect_refusal"]]
        made = [points_made(q["key_points"], a["claims"]) for q, a in real]
        cited = sum(bool({q["expect_record"], *q.get("also_right", [])} & {
            c["parent_id"] for claim in a["claims"] for c in claim["citations"]}) for q, a in real)
        print(f"\n{name} the table: {len(real)} answers")
        print(f"  the law reached the model  {sum(a['found'] for _, a in real)}/{len(real)}")
        print(f"  status                     {dict(Counter(a['status'] for _, a in real))}")
        print(f"  cites a right section      {cited}/{len(real)}")
        print(f"  key points                 {sum(map(sum, made))}/{sum(map(len, made))}")
        print(f"  answers with every point   {sum(map(all, made))}/{len(real)}")
        print(f"  refused when it should     {sum(said_no)}/{len(said_no)}")
    for q in questions if args.show else []:
        print(f"\n=== {q['id']}: {q['question']}   wants {q.get('expect_record') or 'REFUSE'}")
        for name in VERSIONS:
            for run in range(1, args.runs + 1):
                if not (a := done.get((name, run, q["id"]))):
                    continue
                missed = [] if q["expect_refusal"] else [p["point"] for p, ok in zip(
                    q["key_points"], points_made(q["key_points"], a["claims"])) if not ok]
                print(f"  [{name} {run}] {a['status']}{'' if a['found'] else '  LAW NOT FOUND'}"
                      + (f"  MISSED: {'; '.join(missed)}" if missed else ""))
                for c in a["claims"]:
                    where = "; ".join(x["label"].split(", Income")[0] for x in c["citations"])
                    print(f"    - {c['text']}  <{where}>")
                for r in [*a["first_try"][:1], *a["removed"]]:
                    print(f"    x {r['text'][:140]}  <{r['reason'][:140]}>")
    if failed:
        print(f"\n{len(failed)} not done; run again to continue. First: {failed[0]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
