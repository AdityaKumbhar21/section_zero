#!/usr/bin/env python
"""Ask one question and print the cited answer. Needs Qdrant and a Gemini key.

    uv run python scripts/ask.py "How much of my HRA is tax free?"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_zero.core.config import Settings  # noqa: E402
from section_zero.rag.pipeline import Pipeline  # noqa: E402


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print(__doc__)
        return 2
    pipeline = Pipeline.from_settings(Settings.from_env())
    try:
        answer = pipeline.answer(question)
    except Exception as error:  # Gemini busy, over quota or unreachable
        print(f"No answer: {type(error).__name__}: {str(error)[:200]}", file=sys.stderr)
        return 1
    for claim in answer.claims:
        print(f"\n- {claim.text}")
        for c in claim.citations:
            print(f'    {c.label}: "{" ".join(c.quote.split())}"')
    if answer.first_try:
        print(f"\nFirst answer failed a check and was rewritten: {answer.first_try[0].text}\n"
              f"    why: {answer.first_try[0].reason}")
    if answer.removed:
        print(f"\n{len(answer.removed)} statement(s) left out:")
        for r in answer.removed:
            print(f"  x {r.text}\n    why: {r.reason}")
    print(f"\n{answer.message}")
    for line in answer.old_sections:
        print(line)
    for url in sorted({c.source_url for claim in answer.claims for c in claim.citations}):
        print(f"Official text: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
