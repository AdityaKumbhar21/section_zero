"""Everyday names ("NPS", "HRA") and the words the law uses for them.

The model may not use its own knowledge, so it is told these links. Every phrase in
data/everyday_names.json is checked against the parsed law by tests/test_names.py.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parents[4] / "data" / "everyday_names.json"


@lru_cache
def load_names(path: Path = PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def names_in(question: str) -> str:
    """One line for each listed name in the question, or "" if there are none."""
    lines = []
    for entry in load_names():
        used = next((n for n in entry["names"] if re.search(
            rf"(?<!\w){re.escape(n)}(?!\w)", question, re.I)), None)
        if used:
            line = f'- "{used}" means {entry["means"]}. The law\'s words: "{entry["law_says"]}".'
            lines.append(f"{line} {entry['note']}".rstrip())
    return "\n".join(lines)
