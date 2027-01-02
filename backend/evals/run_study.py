#!/usr/bin/env python
"""Compare prompt versions inside the real app, on real people's questions.

    uv run python evals/run_study.py --versions current e
    uv run python evals/run_study.py --versions current e --show
    uv run python evals/run_study.py --thinking medium --only 10   # 10 random real questions

Only the prompt changes: each version gets the same law, models, checks and rewrite.
Uses forum_study.jsonl, plus older questions the app should refuse. It never reads
forum_sealed.jsonl. Answers are saved, so a stopped run continues.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from prompt_versions import build  # noqa: E402
from run_eval import squash  # noqa: E402
from run_fresh import Paced  # noqa: E402
from run_prompts import PER_MINUTE, points_made  # noqa: E402
from run_unused import DECLINED, sample  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag import pipeline as app  # noqa: E402
from section_zero.rag.generation.gemini import _model  # noqa: E402
from section_zero.rag.generation.names import names_in  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402
from section_zero.schemas.answer import Draft  # noqa: E402

BLANK = {"sources": "", "question": "", "names": ""}
now = local()  # which prompt this thread is using


class ChosenPrompt:
    """Takes the place of the app's prompt and gives this thread's version."""

    def invoke(self, values: dict):
        names = names_in(values["question"]) or "None in this question."
        return now.prompt.invoke({**values, "names": names})


class Timed:
    """Notes how long the model took, without the wait for a free slot."""

    def __init__(self, model) -> None:
        self.model = model

    def invoke(self, prompt):
        started = time.time()
        reply = self.model.invoke(prompt)
        now.seconds = round(time.time() - started, 1)
        return reply


class SameLaw:
    """Gives every version the law already found for a question."""

    def __init__(self, found: dict) -> None:
        self.found = found

    def invoke(self, question: str):
        return self.found[question]


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / f"evals/{name}.jsonl").open(encoding="utf-8")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=["current", "e"])
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=26, help="start nothing after this")
    parser.add_argument("--thinking", choices=("low", "medium", "high"), default="low",
                        help="how much the answering model thinks; the checker is unchanged")
    parser.add_argument("--only", type=int, help="this many random real questions, no others")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    study = load("forum_study")
    extra = [q for q in [*load("fresh"), *load("forum"), *sample()] if q["expect_refusal"]]
    if args.only:
        study = random.Random(10).sample([q for q in study if not q["expect_refusal"]], args.only)
        extra = []
    questions = study + extra
    prompts = {v: build(v) for v in args.versions}
    for name, version in prompts.items():
        if version.schema is not Draft:
            raise SystemExit(f"version {name} uses other fields, so it cannot run in the app")
    if "current" in prompts and (prompts["current"].prompt.invoke(BLANK).to_string()
                                 != app.PROMPT.invoke(BLANK).to_string()):
        raise SystemExit("`current` is no longer the app's own prompt")

    settings = Settings.from_env()
    pipeline = app.Pipeline.from_settings(settings)
    # Searching is slow on the free tier (24 questions a minute), so its results are kept.
    by_id = {d.metadata["chunk_id"]: d for d in load_documents(settings.chunks_path)}
    law_path = ROOT / f"data/answers/study_law_old_sections_{settings.context_tokens}.json"
    law = json.loads(law_path.read_text(encoding="utf-8")) if law_path.exists() else {}
    for q in questions:
        if q["question"] not in law:
            kept = within_budget(pipeline.retriever.invoke(q["question"]), pipeline.context_tokens)
            law[q["question"]] = [d.metadata["chunk_id"]
                                  for d in [*kept, *pipeline.extras(q["question"], kept)]]
            law_path.write_text(json.dumps(law, ensure_ascii=False), encoding="utf-8")
    found = {question: [by_id[i] for i in ids] for question, ids in law.items()}
    writer = _model(settings, settings.answer_model, Draft, args.thinking)
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)
    pipeline.retriever, pipeline.extras = SameLaw(found), None
    pipeline.context_tokens = 10**9  # the law is already cut to size
    pipeline.writer, pipeline.checker = Paced(Timed(writer), pace), Paced(pipeline.checker, pace)
    app.PROMPT = ChosenPrompt()

    paths, done = {}, {}
    level = "" if args.thinking == "low" else f"_{args.thinking}"
    for name, version in prompts.items():
        text = version.prompt.invoke(BLANK).to_string() + settings.answer_model
        mark = hashlib.sha256(text.encode()).hexdigest()[:8]
        paths[name] = ROOT / f"data/answers/study_{name}_{mark}{level}.jsonl"
        if paths[name].exists():
            for row in map(json.loads, paths[name].open(encoding="utf-8")):
                done[name, row["run"], row["id"]] = row

    # Versions take turns, so a busy spell at Google hits them alike.
    jobs = [(name, run, q) for run in range(1, args.runs + 1) for q in questions
            for name in args.versions
            if (run == 1 or q in study) and (name, run, q["id"]) not in done]
    stop, lock, failed = [time.time() + args.minutes * 60], Lock(), []

    def ask(job) -> None:
        name, run, q = job
        if time.time() > stop[0]:
            failed.append(f"{name} {run} {q['id']}: not started")
            return
        now.prompt = prompts[name].prompt
        try:
            row = {"id": q["id"], "run": run, **pipeline.answer(q["question"]).model_dump(),
                   "seconds": now.seconds}
        except Exception as error:
            failed.append(f"{name} {run} {q['id']}: {str(error)[:200]}")
            if "PerDay" in str(error):
                stop[0] = 0  # today's limit is used up: asking again cannot work
            return
        with lock, paths[name].open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[name, run, q["id"]] = row

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(ask, jobs))

    real = [q for q in study if not q["expect_refusal"]]
    refuse = [q for q in questions if q["expect_refusal"]]
    print(f"law reached the model: "
          f"{sum(any(squash(q['answer_contains']) in squash(d.metadata['text']) for d in found[q['question']]) for q in real)}"
          f"/{len(real)}")
    # Compare only what every version has answered, so a stopped run stays fair.
    shared = [(run, q) for run in range(1, args.runs + 1) for q in questions
              if all((v, run, q["id"]) in done for v in args.versions)]
    for name in args.versions:
        rows = [(q, done[name, run, q["id"]]) for run, q in shared]
        asked = [(q, a) for q, a in rows if not q["expect_refusal"]]
        made = [points_made(q["key_points"], a["claims"]) for q, a in asked]
        cited = sum(bool({q["expect_record"], *q.get("also_right", [])} & {
            c["parent_id"] for claim in a["claims"] for c in claim["citations"]}) for q, a in asked)
        said_no = [a["status"] in DECLINED for q, a in rows if q["expect_refusal"]]
        print(f"\n{name}: {len(asked)} answers to real questions")
        print(f"  status                    {dict(Counter(a['status'] for _, a in asked))}")
        print(f"  cites a right section     {cited}/{len(asked)}")
        print(f"  key points                {sum(map(sum, made))}/{sum(map(len, made))}")
        print(f"  answers with every point  {sum(map(all, made))}/{len(asked)}")
        print(f"  refused when it should    {sum(said_no)}/{len(said_no)}")
        took = [a["seconds"] for _, a in asked if "seconds" in a]
        if took:
            print(f"  seconds to write, median  {statistics.median(took)}")
        print(f"  rewritten after a check   {sum(bool(a['first_try']) for _, a in asked)}")

    if args.show:
        for q in real + refuse:
            print(f"\n=== {q['id']}: {q['question']}\n    wants "
                  f"{q.get('expect_record') or 'REFUSE'}")
            for name in args.versions:
                for run in range(1, args.runs + 1):
                    a = done.get((name, run, q["id"]))
                    if not a:
                        continue
                    if q["expect_refusal"] and a["status"] in DECLINED:
                        print(f"  [{name} {run}] {a['status']}")
                        continue
                    missed = [] if q["expect_refusal"] else [
                        p["point"] for p, ok in
                        zip(q["key_points"], points_made(q["key_points"], a["claims"])) if not ok]
                    print(f"  [{name} {run}] {a['status']}"
                          + (f"  MISSED: {'; '.join(missed)}" if missed else ""))
                    for c in a["claims"]:
                        where = "; ".join(x["label"].split(",")[0] for x in c["citations"])
                        print(f"    - {c['text']}  <{where}>")
                    for r in [*a["first_try"][:1], *a["removed"]]:
                        print(f"    x {r['text'][:160]}  <{r['reason'][:160]}>")
    if failed:
        print(f"\n{len(failed)} not done; run again to continue. First: {failed[0]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
