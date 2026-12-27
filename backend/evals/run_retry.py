#!/usr/bin/env python
"""Does the second attempt rescue answers that failed a check?

    uv run python evals/run_retry.py

Takes every saved answer that was withheld (all prompt versions), replays it as the
first attempt, and lets the real pipeline write and check the second. Read the output:
a second answer that passed the checks still has to be right.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from prompt_versions import build  # noqa: E402
from run_answers import with_retries  # noqa: E402
from run_eval import build_retrievers  # noqa: E402
from run_prompts import PER_MINUTE, Replay, claim_key, finish, points_made  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.citations.check import check, is_in  # noqa: E402
from section_zero.rag.generation.gemini import build_checker, build_writer  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402
from section_zero.schemas.answer import Draft  # noqa: E402

SAVED = ROOT / "data/answers"


class Turns:
    """Gives the saved reply first, then asks the real model, at the allowed pace."""

    def __init__(self, first, real, pace) -> None:
        self.first, self.real, self.pace = first, real, pace

    def invoke(self, prompt):
        if self.first is not None:
            reply, self.first = self.first, None
            return reply.invoke(prompt) if isinstance(reply, Replay) else {"parsed": reply}

        def call():
            self.pace.acquire()
            return self.real.invoke(prompt)
        return with_retries(call)[0]


def rows(path: Path) -> list[dict]:
    return list(map(json.loads, path.open(encoding="utf-8")))


def withheld(sources_for, questions: dict[str, str]) -> list[tuple[str, str, Draft, dict]]:
    """(where, question id, draft, verdicts) for each distinct withheld answer."""
    found = {}
    for name in ("current", "a", "b", "c", "d"):
        version = build(name)
        for file in sorted((SAVED / "prompts").glob(f"{name}_taxpayer_*_verdicts.jsonl")):
            verdicts: dict[str, dict] = {}
            for r in rows(file):
                verdicts.setdefault(r["id"], {})[r["key"]] = r["verdict"]
            for run in sorted(file.parent.glob(file.name.replace("verdicts", "run*"))):
                for row in rows(run):
                    i = row["id"]
                    draft, _ = version.to_draft(version.schema.model_validate(row["reply"]))
                    if draft.status != "answered":
                        continue
                    done = finish(version, row, sources_for(i), questions[i], verdicts.get(i, {}))
                    if done["status"] == "unverified":
                        found.setdefault((i, draft.claims[0].text), (name, i, draft, verdicts.get(i, {})))
    # Answers saved by the app keep quotes without source numbers, so those are looked up.
    for file in sorted(SAVED.glob("*.jsonl")):
        for a in rows(file):
            old = a.get("first_try") or a.get("removed") or [""]
            if a.get("status") != "unverified" or "reason" not in old[0]:  # early files gave no reason
                continue
            i, claims, verdicts = a["id"], [], {}
            for r in old:
                quotes = [{"source": next((n for n, d in enumerate(sources_for(i), 1)
                                           if is_in(q, d.page_content)), 0), "quote": q}
                          for q in (x if isinstance(x, str) else x["quote"] for x in r["quotes"])]
                claims.append({"text": r["text"], "quotes": quotes})
            draft = Draft(status="answered", claims=claims)
            reasons = {r["text"]: r["reason"] for r in old}
            for c in check(draft, sources_for(i), questions[i])[0]:
                kind, _, why = reasons[c.text].partition(": ")
                bad = kind in ("contradicted", "unsupported")
                verdicts[claim_key(c)] = {"reason": why or "the text says this",
                                          "verdict": kind if bad else "supported"}
            found.setdefault((i, old[0]["text"]), ("app", i, draft, verdicts))
    return list(found.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show the cases, ask nothing")
    args = parser.parse_args()
    settings = Settings.from_env()
    documents = load_documents(settings.chunks_path)
    where = argparse.Namespace(collection=None, qdrant_url=None)
    retriever = dict(build_retrievers(["hybrid"], documents, where))["hybrid"]
    questions = {q["id"]: q["question"] for q in rows(ROOT / "evals/golden.jsonl")}
    points = json.loads((ROOT / "evals/key_points.json").read_text(encoding="utf-8"))
    cache: dict[str, list] = {}

    def sources_for(i: str):
        if i not in cache:
            cache[i] = within_budget(retriever.invoke(questions[i]), settings.context_tokens)
        return cache[i]

    cases = withheld(sources_for, questions)
    if args.list:
        for name, i, draft, _ in cases:
            print(f"{name:8s}{i:24s}{draft.claims[0].text[:150]}")
        print(len(cases), "withheld answers")
        return 0
    # The prompt in use failed only a few times, so those cases get more tries.
    cases += 3 * [case for case in cases if case[0] in ("current", "app")]
    writer, checker = build_writer(settings), build_checker(settings)
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)

    def one(case):
        name, i, draft, verdicts = case
        first = check(draft, sources_for(i), questions[i])[0]
        judge = Turns(Replay(first, verdicts) if first else None, checker, pace)
        try:
            return Pipeline(retriever, Turns(draft, writer, pace), judge, settings.answer_model,
                            settings.context_tokens).answer(questions[i])
        except Exception as error:
            return str(error)[:200]

    rescued = failed = 0
    with ThreadPoolExecutor(6) as pool:
        for (name, i, _, _), a in zip(cases, pool.map(one, cases)):
            print(f"\n=== {i} (first try from: {name}) {questions[i]}")
            if isinstance(a, str):
                failed += 1
                print("  FAILED", a)
                continue
            rescued += a.status == "answered"
            for r in a.first_try[:1]:
                print(f"  FIRST  {r.text}\n     why {r.reason}")
            print(f"  SECOND [{a.status}]")
            for c in a.claims:
                print(f"    - {c.text}  <{'; '.join(x.label.split(',')[0] for x in c.citations)}>")
            for r in a.removed:
                print(f"    x {r.text}  <{r.reason}>")
            made = points_made(points.get(i, []), [c.model_dump() for c in a.claims])
            print(f"  key points {sum(made)}/{len(made)}")
    print(f"\n{rescued} of {len(cases)} withheld answers passed on the second attempt, "
          f"{failed} could not be run")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
