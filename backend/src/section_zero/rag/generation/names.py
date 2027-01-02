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
# These show the law's word for a name, not the rule about it.
ONLY_WORDING = {"act_2025:2", "act_2025:4", "act_2025:402"}


@lru_cache
def load_names(path: Path = PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _entries_in(question: str) -> list[tuple[str, dict]]:
    """Each listed entry the question uses, with the name it used."""
    found = []
    for entry in load_names():
        used = next((n for n in entry["names"] if re.search(
            rf"(?<!\w){re.escape(n)}(?!\w)", question, re.I)), None)
        if used:
            found.append((used, entry))
    return found


def names_in(question: str) -> str:
    """One line for each listed name in the question, or "" if there are none."""
    return "\n".join(
        f'- "{used}" means {e["means"]}. The law\'s words: "{e["law_says"]}". {e["note"]}'.rstrip()
        for used, e in _entries_in(question))


def records_named(question: str) -> list[str]:
    """The sections that hold the rule for the names in the question."""
    return list(dict.fromkeys(e["record"] for _, e in _entries_in(question)
                              if e["record"] not in ONLY_WORDING and "part" not in e))


def parts_named(question: str) -> list[str]:
    """The exact chunks that hold the rule, where one part of a long section does."""
    return list(dict.fromkeys(f"{e['record']}:{e['part']}" for _, e in _entries_in(question)
                              if "part" in e))
