"""Score a chunks file against the question set.

    uv run python evals/run_eval.py data/chunks/chunks.jsonl
    uv run python evals/run_eval.py data/chunks/chunks.jsonl --search keyword vector hybrid
    uv run python evals/run_eval.py data/chunks/arm*.jsonl --category definition table_row
    uv run python evals/run_eval.py data/chunks/chunks.jsonl --wording taxpayer --places 1

The questions and the scoring are identical whichever search is used; only the
retriever changes (see rag/retrieval/search.py). That is what makes the numbers comparable.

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
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from section_zero.rag.retrieval.documents import load_documents  # noqa: E402
from section_zero.rag.retrieval.linked import LinkedRetriever, load_heading_links  # noqa: E402
from section_zero.rag.retrieval.search import (  # noqa: E402
    HYBRID_DEPTH,
    check_index_matches,
    hybrid_retriever,
    keyword_retriever,
    vector_retriever,
)

KS = (1, 3, 5, 10)
# The same comparison by amount of text: is the answer in the first N tokens?
# Counting results instead would favour a search that returns longer chunks.
BUDGETS = (3000, 4000)


def squash(text: str) -> str:
    """Ignore case, line breaks and long dashes, which vary between chunkers."""
    return re.sub(r"[\s—]+", " ", text).strip().lower()


def pieces(question: dict) -> list[dict]:
    """The provisions a full answer needs: one, or two for `also_needs`."""
    extra = question.get("also_needs")
    return [question, extra] if extra else [question]


def within_budget(documents, budget: int) -> list:
    """The results, in order, that fit in this many tokens."""
    kept, used = [], 0
    for document in documents:
        used += int(document.metadata.get("n_tokens") or 0)
        if used > budget:
            break
        kept.append(document)
    return kept


def rank_of_last(ranks: list[int | None]) -> int | None:
    """The rank by which every piece has appeared, or None if one never does."""
    return None if None in ranks else max(ranks)


def score(
    documents, retriever, questions, split=None, categories=None, wording=None, places=None
) -> dict:
    """Run every question through one retriever and count the hits. A question
    with two pieces is a hit only once both have come back."""
    asked = [
        q for q in questions
        if not q["expect_refusal"]
        and (split is None or q["split"] == split)
        and (categories is None or q["category"] in categories)
        and (wording is None or q.get("wording", "source") == wording)
        and (places is None or len(pieces(q)) == places)
    ]
    hits = {f"record@{k}": 0 for k in KS} | {f"answer@{k}": 0 for k in KS}
    hits |= {f"answer@{budget}t": 0 for budget in BUDGETS}
    reciprocal = 0.0
    misses: list[dict] = []

    for question in asked:
        everything = retriever.invoke(question["question"])
        found = everything[: max(KS)]
        for budget in BUDGETS:
            texts = [squash(str(d.metadata.get("text") or ""))
                     for d in within_budget(everything, budget)]
            if all(any(squash(p["answer_contains"]) in t for t in texts) for p in pieces(question)):
                hits[f"answer@{budget}t"] += 1
        record_ranks, answer_ranks = [], []
        for piece in pieces(question):
            want_record = piece["expect_record"]
            want_text = squash(piece["answer_contains"])
            record_ranks.append(next(
                (i + 1 for i, d in enumerate(found) if d.metadata.get("parent_id") == want_record),
                None,
            ))
            answer_ranks.append(next(
                (
                    i + 1
                    for i, d in enumerate(found)
                    if want_text and want_text in squash(str(d.metadata.get("text") or ""))
                ),
                None,
            ))
        rank_record = rank_of_last(record_ranks)
        rank_answer = rank_of_last(answer_ranks)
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
        "chunks": len(documents),
        "questions": len(asked),
        "rates": {name: n / total for name, n in hits.items()},
        "mrr": reciprocal / total,
        "misses": misses,
        "asked_by_category": Counter(q["category"] for q in asked),
    }


def cached(embeddings):
    """Wrap the model so each distinct question is embedded once and kept on
    disk. Scoring three files with two searches would otherwise pay for the
    same 88 questions six times, against a 1,000-a-day free limit."""
    from langchain_classic.embeddings import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore

    return CacheBackedEmbeddings.from_bytes_store(
        embeddings,
        LocalFileStore("data/query_cache"),
        namespace="gemini-embedding-001-3072",
        query_embedding_cache=True,
    )


def build_retrievers(modes, documents, args):
    """One (name, retriever) pair per search mode asked for."""
    out = []
    store = None
    if {"vector", "hybrid", "linked"} & set(modes):
        from dataclasses import replace

        from section_zero.core.config import Settings
        from section_zero.rag.embeddings.gemini import build_embeddings
        from section_zero.rag.retrieval import qdrant

        settings = Settings.from_env()
        if args.collection:
            settings = replace(settings, collection=args.collection)
        if args.qdrant_url:
            settings = replace(settings, qdrant_url=args.qdrant_url)
        client = qdrant.build_client(settings)
        store = qdrant.build_store(client, settings, cached(build_embeddings(settings)))
        check_index_matches(store, documents, settings.collection)

    for mode in modes:
        if mode == "keyword":
            out.append(("keyword", keyword_retriever(documents, k=HYBRID_DEPTH)))
        elif mode == "vector":
            out.append(("vector", vector_retriever(store, k=HYBRID_DEPTH)))
        elif mode == "hybrid":
            out.append(("hybrid", hybrid_retriever(documents, store, k=max(KS))))
        elif mode == "linked":
            base = hybrid_retriever(documents, store, k=max(KS))
            links = load_heading_links("data/parsed/links.jsonl")
            out.append(("linked", LinkedRetriever.build(base, store, documents, links)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("chunks", nargs="+", type=Path)
    ap.add_argument("--golden", type=Path, default=Path("evals/golden.jsonl"))
    ap.add_argument("--search", nargs="+", default=["keyword"],
                    choices=("keyword", "vector", "hybrid", "linked"))
    ap.add_argument("--collection", default=None)
    ap.add_argument("--qdrant-url", default=None)
    ap.add_argument("--split", choices=("train", "holdout"), default=None)
    ap.add_argument("--category", nargs="*", default=None)
    ap.add_argument("--wording", choices=("source", "taxpayer"), default=None,
                    help="source: the Act's own words; taxpayer: everyday words")
    ap.add_argument("--places", type=int, choices=(1, 2), default=None,
                    help="1: the answer is in one chunk; 2: it needs two")
    ap.add_argument("--show-misses", type=int, default=0)
    args = ap.parse_args(argv)

    questions = [
        json.loads(line) for line in args.golden.open(encoding="utf-8") if line.strip()
    ]
    refusals = sum(1 for q in questions if q["expect_refusal"])

    rows = []
    for path in args.chunks:
        documents = load_documents(path)
        for name, retriever in build_retrievers(args.search, documents, args):
            result = score(documents, retriever, questions, args.split, args.category, args.wording, args.places)
            result["file"] = path.name
            result["search"] = name
            rows.append(result)

    label = "file / search"
    width = max(len(label), max(len(f"{r['file']} / {r['search']}") for r in rows))
    header = (
        f"{label:{width}s} {'chunks':>7s} "
        + " ".join(f"{'ans@' + str(k):>7s}" for k in KS)
        + " "
        + " ".join(f"{'ans@' + str(b) + 't':>9s}" for b in BUDGETS)
        + " "
        + " ".join(f"{'rec@' + str(k):>7s}" for k in KS)
        + f" {'MRR':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        line = f"{r['file'] + ' / ' + r['search']:{width}s} {r['chunks']:7d} "
        line += " ".join(f"{r['rates'][f'answer@{k}']:6.1%} " for k in KS)
        line += " ".join(f"{r['rates'][f'answer@{b}t']:8.1%} " for b in BUDGETS)
        line += " ".join(f"{r['rates'][f'record@{k}']:6.1%} " for k in KS)
        line += f"{r['mrr']:6.3f}"
        print(line)

    first = rows[0]
    print(f"\nquestions scored: {first['questions']}  ({dict(first['asked_by_category'])})")
    print(f"refusal questions carried for the generation stage, not scored here: {refusals}")

    if args.show_misses:
        for r in rows:
            print(f"\nanswer text never retrieved ({len(r['misses'])} of "
                  f"{r['questions']}) in {r['file']} / {r['search']}:")
            for question in r["misses"][: args.show_misses]:
                print(f"  [{question['category']}] {question['question'][:88]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
