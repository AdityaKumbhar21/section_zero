#!/usr/bin/env python
"""Score the frozen app once on questions it has never been tuned on.

    uv run python evals/run_fresh.py            # asks what is still unanswered
    uv run python evals/run_fresh.py --show     # also print every answer

fresh.jsonl holds questions from sections no older question used; forum.jsonl holds
real people's wording. They are scored apart. Answers are saved, never asked twice.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from langchain_core.runnables import Runnable  # noqa: E402
from run_answers import with_retries  # noqa: E402
from run_eval import squash  # noqa: E402
from run_prompts import PER_MINUTE, points_made  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402

FROZEN = "answers-frozen-1"
SETS = {"fresh": "new sections", "forum": "real wording"}


class Paced(Runnable):
    """Waits for a slot before each request, and retries when Google is busy."""

    def __init__(self, model, pace) -> None:
        self.model, self.pace = model, pace

    def invoke(self, prompt, config=None, **kwargs):
        def call():
            self.pace.acquire()
            return self.model.invoke(prompt)
        return with_retries(call)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--minutes", type=float, default=14, help="start nothing after this")
    args = parser.parse_args()

    changed = subprocess.run(["git", "diff", "--quiet", FROZEN, "--", "src",
                              "data/everyday_names.json"], cwd=ROOT).returncode
    if changed:
        raise SystemExit(f"the app has changed since {FROZEN}; this score would not be its first")

    questions = [json.loads(line) for name in SETS for line in (ROOT / f"evals/{name}.jsonl").open()]
    path = ROOT / f"data/answers/fresh_{FROZEN}.jsonl"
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
            found = q["expect_refusal"] or any(
                squash(q["answer_contains"]) in squash(d.metadata["text"])
                or d.metadata["parent_id"] in q.get("also_right", []) for d in sent)
            return {"id": q["id"], **answer, "found": found,
                    "sent": [d.metadata["chunk_id"] for d in sent]}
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

    for name, about in SETS.items():
        rows = [(q, done[q["id"]]) for q in questions if q["id"].startswith(name) and q["id"] in done]
        real = [(q, a) for q, a in rows if not q["expect_refusal"]]
        refuse = [a for q, a in rows if q["expect_refusal"]]
        made = [m for q, a in real for m in points_made(q["key_points"], a["claims"])]
        full = sum(all(points_made(q["key_points"], a["claims"])) for q, a in real)
        cited = sum(bool({q["expect_record"], *q.get("also_right", [])} & {
            c["parent_id"] for claim in a["claims"] for c in claim["citations"]}) for q, a in real)
        print(f"\n{about} ({name}): {len(rows)} questions")
        print(f"  the law reached the model   {sum(a['found'] for _, a in real)}/{len(real)}")
        print(f"  answered                    {sum(a['status'] == 'answered' for _, a in real)}/{len(real)}")
        print(f"  cites the expected section  {cited}/{len(real)}")
        print(f"  key points                  {sum(made)}/{len(made)}")
        print(f"  answers with every point    {full}/{len(real)}")
        print(f"  refused when it should      "
              f"{sum(a['status'] in ('not_covered', 'advice') for a in refuse)}/{len(refuse)}")
        print(f"  rewritten after a check     {sum(bool(a['first_try']) for _, a in rows)}")
    if args.show:
        for q in questions:
            a = done.get(q["id"])
            if not a:
                continue
            want = "REFUSE" if q["expect_refusal"] else q["expect_record"]
            print(f"\n{q['id']} [{a['status']}] {q['question']}  wants {want}"
                  f"{'' if a['found'] else '  NOT FOUND BY SEARCH'}")
            for c in a["claims"]:
                print(f"  - {c['text']}  <{'; '.join(x['label'].split(',')[0] for x in c['citations'])}>")
            for r in [*a["first_try"][:1], *a["removed"]]:
                print(f"  x {r['text'][:200]}  <{r['reason'][:260]}>")
            if not q["expect_refusal"]:
                for p, ok in zip(q["key_points"], points_made(q["key_points"], a["claims"])):
                    if not ok:
                        print(f"  MISSED: {p['point']}")
    for row in failed:
        print(f"FAILED {row['id']}: {row['error']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
