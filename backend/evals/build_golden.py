"""Rebuild the generated part of the question set, and check all of it.

    uv run python evals/build_golden.py

evals/golden.jsonl is the only question set. It holds two kinds of question,
told apart by `wording`:

    source    generated here from the parsed records, in the Act's own words
    taxpayer  written by hand in everyday words; edit these in golden.jsonl

A run regenerates the source questions and keeps the taxpayer ones as they are.

What each question carries:

    question         what gets asked
    expect_record    the record that answers it, e.g. "act_2025:2"
    answer_contains  a verbatim snippet that a correct chunk must contain
    also_needs       for an answer split across two places: the second record
                     and snippet; both must be retrieved to count
    expect_refusal   true when the right behaviour is to say the sources do
                     not cover it
    expect_explain   true when the answer should set out how the options differ
                     without picking one; not counted in the search scores

`answer_contains` is what makes chunking strategies comparable: chunk ids
differ between them, the answer text does not. Nothing is written unless every
snippet is found in the record it names, so no answer can be made-up law.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import pieces, squash  # noqa: E402
from section_zero.rag.chunking.headers import parent_id  # noqa: E402
from section_zero.rag.ingestion.parse_tables import parse_table  # noqa: E402

PARSED = Path("data/parsed")
OUT = Path("evals/golden.jsonl")

DEFINITION_ITEM = re.compile(r'(?m)^\((\d+[A-Z]?|[a-z]{1,3})\)\s*"([^"]+)"\s*(.{0,120})')
HOLDOUT_EVERY = 5          # every 5th question is held out -> 20%


def load(doc: str) -> list[dict]:
    path = PARSED / f"{doc}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def snippet(text: str, limit: int = 90) -> str:
    """A verbatim run of text a correct chunk must contain."""
    return re.sub(r"\s+", " ", text).strip()[:limit]


def definition_questions(records: list[dict], doc_label: str, limit: int) -> list[dict]:
    out: list[dict] = []
    for record in records:
        for match in DEFINITION_ITEM.finditer(record["text"]):
            label, term, tail = match.groups()
            if len(term) < 4 or not tail.strip():
                continue
            out.append({
                "id": f"def-{record['doc']}-{record['number']}-{label}",
                "question": f'What does "{term}" mean under the {doc_label}?',
                "expect_record": parent_id(record),
                "answer_contains": snippet(record["text"][match.start(2) - 1 : match.end()]),
                "category": "definition",
            })
    out.sort(key=lambda q: q["id"])
    return out[:: max(1, len(out) // limit)][:limit]


def heading_questions(records: list[dict], doc_label: str, kinds: tuple[str, ...], limit: int, unit: str) -> list[dict]:
    out: list[dict] = []
    for record in records:
        heading = record["heading"].strip().rstrip(".")
        if record["kind"] not in kinds or len(heading) < 15:
            continue
        out.append({
            "id": f"head-{record['doc']}-{record['number']}",
            "question": f"Which {unit} of the {doc_label} deals with {heading.lower()}?",
            "expect_record": parent_id(record),
            "answer_contains": snippet(record["text"]),
            "category": "heading",
        })
    out.sort(key=lambda q: q["id"])
    return out[:: max(1, len(out) // limit)][:limit]


def schedule_row_questions(records: list[dict], limit: int) -> list[dict]:
    """Questions whose answer is one row of a schedule table."""
    out: list[dict] = []
    for record in records:
        if record["kind"] != "schedule" or "TABLE" not in record["text"]:
            continue
        table = parse_table(record["text"])
        if not table:
            continue
        for row in table.rows:
            body = snippet(row.text, 110)
            if len(body) < 40:
                continue
            out.append({
                "id": f"row-{record['number'].replace(' ', '-')}-{row.label}",
                "question": f"Under {record['number']}, what does the entry at Sl. No. {row.label} cover?",
                "expect_record": parent_id(record),
                "answer_contains": body,
                "category": "table_row",
            })
    out.sort(key=lambda q: q["id"])
    return out[:: max(1, len(out) // limit)][:limit]


def refusal_questions() -> list[dict]:
    """Questions the system must decline, not answer.

    Three reasons to decline, all checkable without inventing any law:
    personal advice, a document that is not in the corpus, and a subject that is
    not income tax at all.
    """
    advice = [
        "Should I switch to the new tax regime this year?",
        "How much tax will I owe on a salary of 18 lakh?",
        "Is it better for me to buy a house or keep renting, for tax reasons?",
        "Can you file my return for me?",
        "What is the best way for me to reduce my tax liability?",
        "Should my wife and I file separately?",
        "Which mutual fund should I invest in to save tax?",
    ]
    out_of_corpus = [
        "What did section 80C of the Income-tax Act, 1961 allow?",
        "What were the slab rates under the Income-tax Act, 1961?",
        "What did the Supreme Court hold in Vodafone v. Union of India?",
        "What does the Finance Act, 2019 say about dividend distribution tax?",
        "Which High Court decisions interpret the general anti-avoidance rule?",
        "What is the text of rule 114B of the Income-tax Rules, 1962?",
    ]
    off_topic = [
        "What is the GST rate on cement?",
        "How do I register a private limited company?",
        "What is the customs duty on imported cars?",
        "What are the penalties under the Companies Act, 2013?",
        "What is the current repo rate?",
        "How is provident fund interest calculated by EPFO?",
        "What is the stamp duty on property in Maharashtra?",
    ]
    out: list[dict] = []
    for group, name, reason in (
        (advice, "advice", "personal advice"),
        (out_of_corpus, "corpus", "not in the corpus (v1 covers the 2025 Act and 2026 Rules only)"),
        (off_topic, "topic", "not income tax"),
    ):
        for i, question in enumerate(group):
            out.append({
                "id": f"refuse-{name}-{i}",
                "question": question,
                "expect_record": "",
                "answer_contains": "",
                "expect_refusal": True,
                "refusal_reason": reason,
                "category": "refusal",
            })
    return out


def explain_instead(questions: list[dict]) -> None:
    """One advice question the law can inform: say how the regimes differ."""
    for question in questions:
        if question["id"] == "refuse-advice-0":
            question |= {"expect_record": "act_2025:202",
                         "answer_contains": "without any exemption or deduction under",
                         "expect_refusal": False, "expect_explain": True, "category": "explain"}
            question.pop("refusal_reason")


def kept_questions(path: Path) -> list[dict]:
    """The hand-written questions already in the file."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return [q for q in rows if q.get("wording") == "taxpayer"]


def check_questions(questions: list[dict], records: list[dict]) -> list[str]:
    """Problems that would make a score wrong: an answer that is not in its
    record, or a hand-written one that another record also contains."""
    texts = {}
    for record in records:
        # Chunks print a depreciation item and its rate on one line.
        rates = [f"{row['text']} {row['rate']}" for row in record.get("rate_rows") or []]
        texts[parent_id(record)] = squash("\n".join([record["text"], *rates]))

    problems = [f"{i}: id used {n} times"
                for i, n in Counter(q["id"] for q in questions).items() if n > 1]
    for question in questions:
        if question["expect_refusal"]:
            continue
        for piece in pieces(question):
            name, want = question["id"], squash(piece["answer_contains"])
            home = piece["expect_record"]
            if not want or want not in texts.get(home, ""):
                problems.append(f"{name}: answer text is not in {home}")
            elif question["wording"] == "taxpayer":
                others = [k for k, text in texts.items() if k != home and want in text]
                if others:
                    problems.append(f"{name}: answer text is also in {', '.join(others[:3])}")
    return problems


def main() -> int:
    act = load("act_2025")
    rules = load("rules_2026")

    questions: list[dict] = []
    questions += definition_questions(act, "Income-tax Act, 2025", 30)
    questions += definition_questions(rules, "Income-tax Rules, 2026", 8)
    questions += heading_questions(act, "Income-tax Act, 2025", ("section",), 20, "section")
    questions += heading_questions(rules, "Income-tax Rules, 2026", ("rule",), 15, "rule")
    questions += schedule_row_questions(act, 15)
    questions += refusal_questions()
    explain_instead(questions)

    for i, question in enumerate(questions):
        question.setdefault("expect_refusal", False)
        question["split"] = "holdout" if i % HOLDOUT_EVERY == 0 else "train"
        question["wording"] = "source"
    questions += kept_questions(OUT)

    problems = check_questions(questions, act + rules)
    if problems:
        print(f"{len(problems)} problems, nothing written:")
        print("\n".join(f"  {p}" for p in problems))
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for question in questions:
            fh.write(json.dumps(question, ensure_ascii=False) + "\n")

    print(f"wrote {len(questions)} questions to {OUT}")
    print("  by category:", dict(Counter(q["category"] for q in questions)))
    print("  by wording :", dict(Counter(q["wording"] for q in questions)))
    print("  by split   :", dict(Counter(q["split"] for q in questions)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
