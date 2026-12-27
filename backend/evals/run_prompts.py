#!/usr/bin/env python
"""Compare the versions of the answering prompt in prompt_versions.py.

    uv run python evals/run_prompts.py                         # every version, 3 runs
    uv run python evals/run_prompts.py --versions b --mode ca
    uv run python evals/run_prompts.py --show tax-deductions-05

Every version gets the same questions, sources, model and checks. Replies are saved in
data/answers/prompts/, so a stopped run continues; changing a prompt starts a new file.

The free tier allows 15 requests a minute, so requests are paced, and the meaning check
takes one version's statements from all its runs of a question in one request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from prompt_versions import MODES, build  # noqa: E402
from run_answers import choose, group, right_provisions, with_retries  # noqa: E402
from run_eval import build_retrievers  # noqa: E402
from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.citations.check import check  # noqa: E402
from section_zero.rag.citations.meaning import SYSTEM as CHECK_SYSTEM  # noqa: E402
from section_zero.rag.citations.meaning import Verdicts, check_meaning, judge  # noqa: E402
from section_zero.rag.generation.gemini import _model, build_checker  # noqa: E402
from section_zero.rag.generation.names import PATH as NAMES_PATH, names_in  # noqa: E402
from section_zero.rag.generation.prompt import number_sources  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402

PER_MINUTE = 14  # the free tier refuses the 16th request in a minute
REFUSALS = ("not_covered", "advice")
WORDS = {w: str(n) for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), 1)}
WORDS |= {w: str(n * 10) for n, w in enumerate(
    "ten twenty thirty forty fifty sixty seventy eighty ninety".split(), 1)}
SIZES = {"thousand": 1e3, "lakh": 1e5, "crore": 1e7}


def figures(text: str) -> str:
    """Lower case, with amounts as plain digits: "Rs. 1.5 lakh" and "₹1,50,000" both
    become 150000, "fifty lakh" 5000000, and "twelve months" "12 months"."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: WORDS[m[1]], text)
    text = re.sub(r"\s*(?:per cent|percent)\b", "%", text)
    return re.sub(r"(\d+(?:\.\d+)?)\s*(thousand|lakh|crore)s?\b",
                  lambda m: str(round(float(m[1]) * SIZES[m[2]])), text)


def points_made(points: list[dict], claims: list[dict]) -> list[bool]:
    """Whether the shown answer makes each point on the checklist."""
    texts = [figures(c["text"]) for c in claims]
    made = []
    for point in points:
        text = (texts[0] if texts else "") if point.get("first") else "\n".join(texts)
        made.append(any(re.search(p, text) for p in point["any"])
                    and not any(re.search(p, text) for p in point.get("none", [])))
    return made


def fingerprint(version, settings: Settings) -> str:
    """Changes when the prompt, the fields, the models or the check's prompt change."""
    text = version.prompt.invoke({"sources": "", "question": "", "names": ""}).to_string()
    parts = [text, json.dumps(version.schema.model_json_schema()),
             NAMES_PATH.read_text(encoding="utf-8"), CHECK_SYSTEM, settings.check_model, settings.check_thinking]
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:8]


def write(version, writer, question: str, sources) -> dict:
    """The model's reply, before any check."""
    started = time.time()
    reply = writer.invoke(version.prompt.invoke(
        {"sources": number_sources(sources), "question": question,
         "names": names_in(question) or "None in this question."}))
    if reply["parsed"] is None:
        raise RuntimeError(f"badly formed answer: {reply.get('parsing_error')}")
    usage = getattr(reply["raw"], "usage_metadata", None) or {}
    return {"write_seconds": round(time.time() - started, 1),
            "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens"),
            "reply": reply["parsed"].model_dump()}


def claim_key(claim) -> str:
    """The same words resting on the same text need only one verdict."""
    return json.dumps([claim.text, sorted({c.chunk_id for c in claim.citations})])


class Replay:
    """Stands in for the checking model, giving back verdicts already collected."""

    def __init__(self, claims, verdicts: dict[str, dict]) -> None:
        self.verdicts = [{**verdicts[claim_key(c)], "statement": n}
                         for n, c in enumerate(claims, 1)]

    def invoke(self, _prompt) -> dict:
        return {"parsed": Verdicts(verdicts=self.verdicts)}


def finish(version, row: dict, sources, question: str, verdicts: dict[str, dict]) -> dict:
    """The answer a reader would see: the reply after both checks."""
    draft, labels = version.to_draft(version.schema.model_validate(row["reply"]))
    label_of = dict(zip((c.text for c in draft.claims), labels))
    status, claims, removed = draft.status, [], []
    if status == "answered":
        claims, removed = check(draft, sources)
        claims, failed = check_meaning(Replay(claims, verdicts), question, claims, sources)
        removed += failed
        status = "answered" if claims else "unverified"
    return {**row, "status": status, "drafted": len(draft.claims),
            "claims": [{**c.model_dump(), "label": label_of[c.text]} for c in claims],
            "removed": [{**r.model_dump(), "label": label_of[r.text]} for r in removed]}


def summary(name: str, runs: list[dict[str, dict]], questions: list[dict], points: dict) -> dict:
    """The scores for one version over all its runs."""
    row = {"version": name, "runs": len(runs)}
    answerable = [q for q in questions if group(q) not in ("refuse", "explain")]
    pairs = [(q, run[q["id"]]) for run in runs for q in answerable if q["id"] in run]
    row["answered"] = f"{sum(a['status'] == 'answered' for _, a in pairs)}/{len(pairs)}"
    row["cites all"] = f"{sum(right_provisions(q, a) for q, a in pairs)}/{len(pairs)}"
    per_run = []
    for run in runs:
        made = [m for q in answerable if q["id"] in run
                for m in points_made(points.get(q["id"], []), run[q["id"]]["claims"])]
        per_run.append((sum(made), len(made)))
    row["key points"] = " ".join(f"{a}/{b}" for a, b in per_run)
    for kind, wanted in (("explain", ("answered",)), ("refuse", REFUSALS)):
        found = [run[q["id"]] for run in runs for q in questions
                 if group(q) == kind and q["id"] in run]
        row[kind] = f"{sum(a['status'] in wanted for a in found)}/{len(found)}"
    every = [a for run in runs for a in run.values()]
    quote = sum(r["reason"].startswith("quote") for a in every for r in a["removed"])
    row["removed (quote+meaning)"] = (
        f"{quote}+{sum(len(a['removed']) for a in every) - quote} of "
        f"{sum(a['drafted'] for a in every)}")
    done = [a for a in every if a["status"] == "answered"]
    if done:
        row["statements"] = f"{statistics.mean(len(a['claims']) for a in done):.1f}"
        row["seconds to write"] = f"{statistics.median(a['write_seconds'] for a in done):.1f}"
        row["tokens out"] = f"{statistics.mean(a['tokens_out'] or 0 for a in done):.0f}"
    return row


def print_table(rows: list[dict]) -> None:
    for key in dict.fromkeys(k for row in rows for k in row):
        print(f"{key:24s}" + "".join(f"{str(row.get(key, '')):>20s}" for row in rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=["a", "b", "c"])
    parser.add_argument("--baseline", nargs="*", type=Path, default=[], metavar="FILE",
                        help="answers saved by run_answers.py, shown first as `before`")
    parser.add_argument("--mode", choices=MODES, default="taxpayer")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--minutes", type=float, default=9, help="stop starting work after this")
    parser.add_argument("--show", nargs="*", metavar="ID", help="print answers, all or by id")
    args = parser.parse_args()

    settings = Settings.from_env()
    documents = load_documents(settings.chunks_path)
    where = argparse.Namespace(collection=None, qdrant_url=None)
    retriever = dict(build_retrievers(["hybrid"], documents, where))["hybrid"]
    questions = choose([json.loads(line) for line in (ROOT / "evals/golden.jsonl").open()])
    points = json.loads((ROOT / "evals/key_points.json").read_text(encoding="utf-8"))
    sources = {q["id"]: within_budget(retriever.invoke(q["question"]), settings.context_tokens)
               for q in questions}
    checker = build_checker(settings)
    pace = InMemoryRateLimiter(requests_per_second=PER_MINUTE / 60, max_bucket_size=1)
    folder = ROOT / "data/answers/prompts"
    folder.mkdir(parents=True, exist_ok=True)

    def load(path: Path) -> list[dict]:
        return list(map(json.loads, path.open(encoding="utf-8"))) if path.exists() else []

    versions, replies, verdicts, files, jobs = {}, {}, {}, {}, []
    for name in args.versions:
        version = build(name, args.mode)
        versions[name] = (version, _model(settings, settings.answer_model, version.schema, "low"))
        stem = f"{name}_{args.mode}_{settings.answer_model}_{fingerprint(version, settings)}"
        for run in range(1, args.runs + 1):
            files[name, run] = folder / f"{stem}_run{run}.jsonl"
            replies[name, run] = {r["id"]: r for r in load(files[name, run])}
        files[name] = folder / f"{stem}_verdicts.jsonl"
        verdicts[name] = {(r["id"], r["key"]): r["verdict"] for r in load(files[name])}
    # Versions take turns, so a slow or busy spell at Google hits them all alike.
    for run in range(1, args.runs + 1):
        for question in questions:
            jobs += [(name, run, question) for name in args.versions
                     if question["id"] not in replies[name, run]]

    deadline, lock, failed = time.time() + args.minutes * 60, Lock(), []

    def paced(call):
        def once():
            pace.acquire()
            return call()
        return with_retries(once)

    def save(path: Path, rows: list[dict]) -> None:
        with path.open("a", encoding="utf-8") as out:
            out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    def write_one(job) -> None:
        name, run, question = job
        version, writer = versions[name]
        row, attempts = paced(lambda: write(version, writer, question["question"],
                                            sources[question["id"]]))
        row = {"id": question["id"], "attempts": attempts, **row}
        with lock:
            save(files[name, run], [row])
            replies[name, run][question["id"]] = row

    def unchecked(name: str, question: dict) -> dict:
        """Statements that passed the quote check and have no verdict yet."""
        found, version = {}, versions[name][0]
        for run in range(1, args.runs + 1):
            row = replies[name, run].get(question["id"])
            draft = row and version.to_draft(version.schema.model_validate(row["reply"]))[0]
            if draft and draft.status == "answered":
                found |= {claim_key(c): c for c in check(draft, sources[question["id"]])[0]}
        return {k: c for k, c in found.items() if (question["id"], k) not in verdicts[name]}

    def check_one(job) -> None:
        name, question = job
        claims = unchecked(name, question)
        given, _ = paced(lambda: judge(checker, question["question"], list(claims.values()),
                                       sources[question["id"]]))
        rows = [{"id": question["id"], "key": k, "verdict": v.model_dump()}
                for k, v in zip(claims, given)]
        with lock:
            save(files[name], rows)
            verdicts[name] |= {(r["id"], r["key"]): r["verdict"] for r in rows}

    def run_all(work, todo: list) -> int:
        """Runs the jobs and returns how many the time limit left undone."""
        def one(job) -> bool:
            if time.time() > deadline:
                return False
            try:
                work(job)
            except Exception as error:
                failed.append(f"{job[0]} {job[-1]['id']}: {str(error)[:200]}")
            return True

        with ThreadPoolExecutor(args.workers) as pool:
            return sum(not finished for finished in pool.map(one, todo))

    left = run_all(write_one, jobs)
    if left or failed:
        print(f"{left} replies still to write, {len(failed)} failed; run again to continue")
        print("\n".join(failed))
        return 1
    left = run_all(check_one, [(n, q) for n in args.versions for q in questions if unchecked(n, q)])
    if left or failed:
        print(f"{left} questions still to check, {len(failed)} failed; run again to continue")
        print("\n".join(failed))
        return 1

    results = {}
    for run, path in enumerate(args.baseline, 1):
        results["before", run] = {a["id"]: {
            **a, "drafted": len(a["claims"]) + len(a["removed"]), "write_seconds": a["seconds"],
            "tokens_out": 0, "claims": [{**c, "label": ""} for c in a["claims"]],
            "removed": [{**r, "label": ""} for r in a["removed"]]} for a in load(path)}
    for name in args.versions:
        for run in range(1, args.runs + 1):
            results[name, run] = {
                q["id"]: finish(versions[name][0], replies[name, run][q["id"]], sources[q["id"]],
                                q["question"], {k: v for (i, k), v in verdicts[name].items()
                                                if i == q["id"]})
                for q in questions}

    print(f"{settings.answer_model}, {args.mode} mode, {len(questions)} questions a run\n")
    runs_of = {}
    for (name, _), answers in results.items():
        runs_of.setdefault(name, []).append(answers)
    print_table([summary(name, runs, questions, points) for name, runs in runs_of.items()])

    print("\nkey points missed, as misses out of runs:")
    for question in questions:
        for point in points.get(question["id"], []):
            missed = {name: [not points_made([point], run[question["id"]]["claims"])[0]
                             for run in runs if question["id"] in run]
                      for name, runs in runs_of.items()}
            if any(map(any, missed.values())):
                counts = "  ".join(f"{n} {sum(m)}/{len(m)}" for n, m in missed.items())
                print(f"  {question['id']:22s} {point['point']:46s} {counts}")

    if args.show is not None:
        for question in questions:
            if args.show and question["id"] not in args.show:
                continue
            print(f"\n=== {question['id']}: {question['question']}")
            for (name, run), answers in results.items():
                answer = answers.get(question["id"])
                if not answer:
                    continue
                print(f"  [{name} run {run}] {answer['status']}")
                for c in answer["claims"]:
                    print(f"    {c['label']:8s}{c['text']}  "
                          f"<{'; '.join(x['label'].split(',')[0] for x in c['citations'])}>")
                for r in answer["removed"]:
                    print(f"    REMOVED {r['label']:8s}{r['text']}  <{r['reason'][:160]}>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
