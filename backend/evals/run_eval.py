"""Score a chunks file against the question set.

    uv run python evals/run_eval.py data/chunks/chunks.jsonl
    uv run python evals/run_eval.py data/chunks/arm*.jsonl --compare

Search here is keyword matching (BM25), not embeddings. That is deliberate for
now: it needs no API key, costs nothing, runs in a second and gives the same
answer every time, so it measures the chunking itself rather than the embedding
model. When embeddings exist, the same questions and the same scoring work
unchanged -- only the search function is swapped.

Two things are measured:

  record hit@k   did the right section/rule appear in the top k results
  answer hit@k   did any of the top k chunks actually contain the answer text

The second matters more. Chunk ids differ between chunking strategies, so only
"was the answer text in what came back" compares them fairly. A strategy can win
on record hit@k while handing the model a chunk that does not contain the
answer, which for a system that must cite the exact provision is a failure.

Refusal questions are not scored here: deciding to refuse is the generation
step's job, not retrieval's. They are counted and carried for that stage.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")
KS = (1, 3, 5, 10)


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    """Keyword search. Standard BM25, written out so there is no dependency."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.lengths = [len(d) for d in docs]
        self.avg_len = sum(self.lengths) / max(1, len(docs))
        self.freqs = [Counter(d) for d in docs]
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        n = len(docs)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()
        }
        self.postings: dict[str, list[int]] = {}
        for i, doc in enumerate(docs):
            for term in set(doc):
                self.postings.setdefault(term, []).append(i)

    def top(self, query: list[str], k: int) -> list[int]:
        scores: dict[int, float] = {}
        for term in query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                freq = self.freqs[i][term]
                norm = freq + self.k1 * (
                    1 - self.b + self.b * self.lengths[i] / self.avg_len
                )
                scores[i] = scores.get(i, 0.0) + idf * freq * (self.k1 + 1) / norm
        return sorted(scores, key=lambda i: -scores[i])[:k]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def score_file(
    path: Path, questions: list[dict], split: str | None, categories: list[str] | None = None
) -> dict:
    chunks = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    index = BM25([tokenize(c["embed_text"]) for c in chunks])
    bodies = [squash(c["text"]) for c in chunks]
    parents = [c["parent_id"] for c in chunks]

    asked = [
        q for q in questions
        if not q["expect_refusal"]
        and (split is None or q["split"] == split)
        and (categories is None or q["category"] in categories)
    ]
    hits = {f"record@{k}": 0 for k in KS} | {f"answer@{k}": 0 for k in KS}
    reciprocal = 0.0
    misses: list[dict] = []

    for question in asked:
        ranked = index.top(tokenize(question["question"]), max(KS))
        want_record = question["expect_record"]
        want_text = squash(question["answer_contains"])

        rank_record = next(
            (i + 1 for i, c in enumerate(ranked) if parents[c] == want_record), None
        )
        rank_answer = next(
            (i + 1 for i, c in enumerate(ranked) if want_text and want_text in bodies[c]),
            None,
        )
        for k in KS:
            if rank_record and rank_record <= k:
                hits[f"record@{k}"] += 1
            if rank_answer and rank_answer <= k:
                hits[f"answer@{k}"] += 1
        reciprocal += 1 / rank_answer if rank_answer else 0.0
        if not rank_answer:
            misses.append(question)

    total = max(1, len(asked))
    return {
        "file": path.name,
        "chunks": len(chunks),
        "questions": len(asked),
        "rates": {name: n / total for name, n in hits.items()},
        "mrr": reciprocal / total,
        "misses": misses,
        "by_category": {
            cat: sum(
                1 for q in misses if q["category"] == cat
            )
            for cat in sorted({q["category"] for q in asked})
        },
        "asked_by_category": Counter(q["category"] for q in asked),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("chunks", nargs="+", type=Path)
    ap.add_argument("--golden", type=Path, default=Path("evals/golden.jsonl"))
    ap.add_argument("--split", choices=("train", "holdout"), default=None,
                    help="score only one split; default scores all questions")
    ap.add_argument("--category", nargs="*", default=None,
                    help="score only these categories, e.g. definition table_row")
    ap.add_argument("--show-misses", type=int, default=0,
                    help="print this many questions whose answer text never came back")
    args = ap.parse_args(argv)

    questions = [json.loads(line) for line in args.golden.open(encoding="utf-8") if line.strip()]
    refusals = sum(1 for q in questions if q["expect_refusal"])

    results = [score_file(path, questions, args.split, args.category) for path in args.chunks]

    header = f"{'file':28s} {'chunks':>7s} " + " ".join(f"{'ans@' + str(k):>7s}" for k in KS) + \
             " " + " ".join(f"{'rec@' + str(k):>7s}" for k in KS) + f" {'MRR':>6s}"
    print(header)
    print("-" * len(header))
    for r in results:
        row = f"{r['file']:28s} {r['chunks']:7d} "
        row += " ".join(f"{r['rates'][f'answer@{k}']:6.1%} " for k in KS)
        row += " ".join(f"{r['rates'][f'record@{k}']:6.1%} " for k in KS)
        row += f"{r['mrr']:6.3f}"
        print(row)

    first = results[0]
    print(f"\nquestions scored: {first['questions']}"
          f"  ({dict(first['asked_by_category'])})")
    print(f"refusal questions carried for the generation stage, not scored here: {refusals}")

    if args.show_misses:
        print(f"\nanswer text never retrieved ({len(first['misses'])} of "
              f"{first['questions']}) in {first['file']}:")
        for question in first["misses"][: args.show_misses]:
            print(f"  [{question['category']}] {question['question'][:88]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
