#!/usr/bin/env python
"""Score written answers on a fixed set of training questions.

    uv run python evals/run_answers.py            # 32 questions
    uv run python evals/run_answers.py --show     # also print every answer

Answers are saved in data/answers/, so a stopped run continues where it was.
Changing a model, a prompt or the amount of text starts a new file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from run_eval import build_retrievers, pieces, squash  # noqa: E402
from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.embeddings.gemini import is_rate_limit, wait_for  # noqa: E402
from section_zero.rag.generation.gemini import build_checker, build_writer  # noqa: E402
from section_zero.rag.citations.meaning import SYSTEM as CHECK_SYSTEM  # noqa: E402
from section_zero.rag.generation.names import PATH as NAMES_PATH  # noqa: E402
from section_zero.rag.generation.prompt import RETRY, SYSTEM  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402
from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.extras import Extras  # noqa: E402
from section_zero.rag.retrieval.linked import load_heading_links  # noqa: E402
from section_zero.rag.retrieval.old_sections import OldSections  # noqa: E402
from section_zero.rag.retrieval.search import within_budget  # noqa: E402

SIZES = {"one place": 12, "two places": 6, "generated": 4, "refuse": 10}
ATTEMPTS = 4


def group(question: dict) -> str:
    if question["expect_refusal"]:
        return "refuse"
    if question.get("expect_explain"):
        return "explain"
    if "also_needs" in question:
        return "two places"
    return "one place" if question["wording"] == "taxpayer" else "generated"


def choose(questions: list[dict]) -> list[dict]:
    """Training questions spread evenly over each group; the same every run."""
    chosen = []
    for name, size in SIZES.items():
        # The two "explain" questions used to be refusals; kept there so the set is unchanged.
        groups = ("refuse", "explain") if name == "refuse" else (name,)
        pool = [q for q in questions if group(q) in groups and q["split"] == "train"]
        chosen += [pool[i * len(pool) // size] for i in range(min(size, len(pool)))]
    return chosen


def choose_unseen(questions: list[dict], one_place: int = 8, two_places: int = 4) -> list[dict]:
    """Taxpayer-worded training questions no prompt was tuned on, spread evenly."""
    seen = {q["id"] for q in choose(questions)}
    chosen = []
    for name, size in (("one place", one_place), ("two places", two_places)):
        pool = [q for q in questions
                if group(q) == name and q["split"] == "train" and q["id"] not in seen]
        # Starts half a step in, so it is not always the first of each topic.
        chosen += [pool[(2 * i + 1) * len(pool) // (2 * size)] for i in range(size)]
    return chosen


def right_provisions(question: dict, answer: dict) -> bool:
    """Whether every provision the question needs is cited."""
    cited = {c["parent_id"] for claim in answer["claims"] for c in claim["citations"]}
    return all(piece["expect_record"] in cited for piece in pieces(question))


def with_retries(call):
    """The result and the number of attempts, waiting when the model is busy."""
    for attempt in range(ATTEMPTS):
        try:
            return call(), attempt + 1
        except Exception as error:
            busy = is_rate_limit(error) or any(code in str(error) for code in ("503", "504"))
            if not busy or attempt == ATTEMPTS - 1:
                raise
            time.sleep(wait_for(error, attempt))
    raise RuntimeError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    settings = Settings.from_env()
    documents = load_documents(settings.chunks_path)
    where = argparse.Namespace(collection=None, qdrant_url=None)
    retriever = dict(build_retrievers(["hybrid"], documents, where))["hybrid"]
    old = OldSections.load(settings.mapping_path, documents)
    extras = Extras(retriever.retrievers[1].vectorstore, documents,
                    load_heading_links(settings.links_path), old)
    pipeline = Pipeline(retriever, build_writer(settings), build_checker(settings),
                        settings.answer_model, settings.context_tokens, extras, old)

    def sent(question: str) -> list:
        """The chunks the model is given."""
        kept = within_budget(retriever.invoke(question), settings.context_tokens)
        return [*kept, *extras(question, kept)]

    version = hashlib.sha256((SYSTEM + RETRY + "whole cited sections, extras, old sections" + CHECK_SYSTEM
                              + NAMES_PATH.read_text(encoding="utf-8") + settings.check_model
                              + settings.check_thinking + settings.answer_thinking).encode()).hexdigest()[:8]
    path = Path(f"data/answers/{settings.answer_model}_{settings.context_tokens}_{version}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        done = {r["id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}

    questions = choose([json.loads(line) for line in (ROOT / "evals/golden.jsonl").open()])

    def ask(question: dict) -> dict:
        def once() -> dict:
            started = time.time()
            answer = pipeline.answer(question["question"]).model_dump()
            return {"id": question["id"], "seconds": round(time.time() - started, 1), **answer}

        try:
            result, attempts = with_retries(once)
            return {**result, "attempts": attempts}
        except Exception as error:
            return {"id": question["id"], "error": str(error)[:300]}

    failed = []
    with ThreadPoolExecutor(args.workers) as pool, path.open("a", encoding="utf-8") as out:
        for result in pool.map(ask, [q for q in questions if q["id"] not in done]):
            if "error" in result:
                failed.append(result)
                continue
            done[result["id"]] = result
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()

    print(f"{settings.answer_model}, {settings.context_tokens} tokens of law text, {path}")
    for name in (*SIZES, "explain"):
        rows = [(q, done[q["id"]]) for q in questions if group(q) == name and q["id"] in done]
        if name == "refuse":
            good = sum(a["status"] in ("not_covered", "advice") for _, a in rows)
            print(f"{name:11s} {good}/{len(rows)} refused")
            continue
        answered = sum(a["status"] == "answered" for _, a in rows)
        cited = sum(right_provisions(q, a) for q, a in rows)
        found = sum(all(any(squash(p["answer_contains"]) in squash(d.metadata["text"])
                            for d in sent(q["question"]))
                        for p in pieces(q)) for q, _ in rows)
        print(f"{name:11s} {found}/{len(rows)} found by search, {answered} answered, "
              f"{cited} cite every provision needed")
    answers = [done[q["id"]] for q in questions if q["id"] in done]
    removed = sum(len(a["removed"]) for a in answers)
    total = removed + sum(len(a["claims"]) for a in answers)
    times = sorted(a["seconds"] for a in answers) or [0]
    print(f"claims: {total}, of which {removed} removed by the checks")
    again = [a for a in answers if a["first_try"]]
    print(f"rewritten after a failed check: {len(again)}, of which "
          f"{sum(a['status'] == 'answered' for a in again)} then passed")
    print(f"answers that needed more than one attempt: {sum(a['attempts'] > 1 for a in answers)}")
    print(f"seconds per answer: median {times[len(times) // 2]}, slowest {times[-1]}")

    for q in questions:
        a = done.get(q["id"])
        if a and (args.show or a["removed"]
                  or (group(q) == "refuse") != (a["status"] in ("not_covered", "advice"))
                  or (group(q) != "refuse" and not right_provisions(q, a))):
            needs = [p["expect_record"] for p in pieces(q)] if group(q) != "refuse" else []
            print(f"\n{q['id']} [{a['status']}] {q['question']}  needs {needs}")
            for claim in a["claims"]:
                print(f"  - {claim['text']}  <{'; '.join(c['label'] for c in claim['citations'])}>")
            for text in a["removed"]:
                print(f"  x {text['text']}  <{text['reason']}>")
    for f in failed:
        print(f"\nFAILED {f['id']}: {f['error']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
