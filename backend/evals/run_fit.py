#!/usr/bin/env python
"""Does the meaning check stop a real rule used for the wrong person or situation?

    uv run python evals/run_fit.py --versions words field --only misled --runs 2
    uv run python evals/run_fit.py --versions current words

Replays saved answers through the check alone, one request each, so only the check
differs. misled: real law that did not fit, from run_missing.py, labelled by hand.
fair: its other answers. good: complete answers, which must be kept. Saved as it goes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from pydantic import Field  # noqa: E402
from run_fresh import Paced  # noqa: E402
from run_missing import right_records  # noqa: E402
from run_prompts import PER_MINUTE, points_made  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.citations import meaning  # noqa: E402
from section_zero.rag.generation.gemini import _model  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402
from section_zero.schemas.answer import Claim  # noqa: E402

MISLED = {"fresh-30", "fresh-31", "study-04", "study-09", "study-20", "study-27"}
ANSWERS = ROOT / "data/answers"

FIT = """\
Also check that the rule fits the question. A rule can be real but made for someone or \
something else, such as a rule for companies used to answer a salaried person. Find who \
and what the text says the rule covers: the kind of person, asset, income, payment or \
notice. If the question is clearly about a different kind, the statement is \
"unsupported", even when it repeats the text correctly. The rule does fit if it is a \
general rule that includes this case, if the question leaves that detail open, or if the \
statement itself says who or what the rule is for.

Then give a verdict:"""


class FitVerdict(meaning.Verdict):
    covers: str = Field(description="Who and what the cited rule covers, in a few words, and "
                                    "whether the question is about that")


class FitVerdicts(meaning.Verdicts):
    verdicts: list[FitVerdict] = Field(description="Exactly one for each statement")


def prompt_with(system: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", system), meaning.PROMPT.messages[1]])


def versions() -> dict:
    """Each version's prompt and reply shape."""
    assert "Then give a verdict:" in meaning.SYSTEM
    fit = meaning.SYSTEM if FIT in meaning.SYSTEM else meaning.SYSTEM.replace(
        "Then give a verdict:", FIT)
    return {"current": (meaning.SYSTEM, meaning.Verdicts), "words": (fit, meaning.Verdicts),
            "field": (fit, FitVerdicts)}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def cases() -> list[tuple[str, dict, dict]]:
    """(group, question, saved answer)."""
    asked = {q["id"]: q for name in ("fresh", "forum_study", "old_numbers")
             for q in load(ROOT / f"evals/{name}.jsonl")}
    found = [("misled" if a["id"] in MISLED else "fair", asked[a["id"]], a)
             for a in load(ANSWERS / "missing_83943595.jsonl") if a["status"] == "answered"]
    for name in ("study_e_cccb979d_medium", "old_with_f49b1c2f"):
        for a in load(ANSWERS / f"{name}.jsonl"):
            q = asked.get(a["id"])
            if a["run"] == 1 and q and not q["expect_refusal"] and a["status"] == "answered" \
                    and all(points_made(q["key_points"], a["claims"])):
                found.append(("good", q, a))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=["current", "words"])
    parser.add_argument("--only", nargs="+", default=["misled", "fair", "good"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--thinking", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    settings = Settings.from_env()
    app, known = Pipeline.from_settings(settings), versions()
    chunks = {d.metadata["chunk_id"]: d for d in load_documents(settings.chunks_path)}
    chosen = [c for c in cases() if c[0] in args.only]
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)

    path = ANSWERS / "fit_checks.jsonl"
    marks = {v: hashlib.sha256((system + json.dumps(shape.model_json_schema())
                                + settings.check_model + args.thinking).encode()
                               ).hexdigest()[:8] for v, (system, shape) in known.items()}
    done = {(r["mark"], r["group"], r["id"], r["run"]): r["verdicts"]
            for r in (load(path) if path.exists() else [])}

    sources = {}
    for group, q, a in chosen:
        kept = within_budget(app.retriever.invoke(q["question"]), app.context_tokens)
        gone = set() if group == "good" else right_records(q)
        sent = [d for d in [*kept, *app.extras(q["question"], kept)]
                if d.metadata["parent_id"] not in gone]
        cited = [chunks[c["chunk_id"]] for claim in a["claims"] for c in claim["citations"]]
        sources[group, q["id"]] = list({d.metadata["chunk_id"]: d for d in [*sent, *cited]}.values())

    lock, failed = Lock(), []

    def run(job) -> None:
        version, n, (group, q, a) = job
        system, shape = known[version]
        checker = prompt_checker(system, Paced(_model(settings, settings.check_model, shape,
                                                      args.thinking), pace))
        try:
            verdicts = [v.model_dump() for v in meaning.judge(
                checker, q["question"], [Claim.model_validate(c) for c in a["claims"]],
                sources[group, q["id"]])]
        except Exception as error:
            failed.append(f"{version} {q['id']}: {str(error)[:150]}")
            return
        with lock, path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"mark": marks[version], "version": version, "group": group,
                                  "id": q["id"], "run": n, "verdicts": verdicts}) + "\n")
            done[marks[version], group, q["id"], n] = verdicts

    def prompt_checker(system: str, model):
        """Swaps in this version's instructions; the message itself is built by the app."""
        from langchain_core.runnables import RunnableLambda

        def swap(value):
            first = prompt_with(system).messages[0].format()
            return model.invoke([first, *value.to_messages()[1:]])
        return RunnableLambda(swap)

    started = time.time()
    jobs = [(v, n, c) for n in range(1, args.runs + 1) for c in chosen for v in args.versions
            if (marks[v], c[0], c[1]["id"], n) not in done]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run, jobs))
    print(f"{len(jobs)} requests, {time.time() - started:.0f}s")

    for version in args.versions:
        print(f"\n{version}")
        tally = defaultdict(list)
        for group, q, a in chosen:
            for n in range(1, args.runs + 1):
                if verdicts := done.get((marks[version], group, q["id"], n)):
                    bad = [v for v in verdicts if v["verdict"] != "supported"]
                    withheld = verdicts[0]["verdict"] != "supported"
                    tally[group].append((withheld, len(bad), len(verdicts)))
                    if bad and (args.show or group != "fair"):
                        print(f"  {group} {q['id']} [{n}] {'WITHHELD' if withheld else 'trimmed'}: "
                              f"{a['claims'][bad[0]['statement'] - 1]['text'][:110]}\n"
                              f"      why: {bad[0]['reason'][:230]}")
        for group, rows in tally.items():
            print(f"  {group:7s} withheld {sum(r[0] for r in rows)}/{len(rows)}, statements "
                  f"removed {sum(r[1] for r in rows)}/{sum(r[2] for r in rows)}")
    if failed:
        print(f"\n{len(failed)} not done; run again. First: {failed[0]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
