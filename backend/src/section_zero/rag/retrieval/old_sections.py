"""Finds 1961 Act section numbers in a question, and says where each one is now.

"80C" is section 123 of the 2025 Act. The links come from data/mappings/sections.csv
(scripts/build_mapping.py), read into memory once. Nothing here is guessed.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, NamedTuple

WORD = r"(?:\bu/\s?s\.?|\bsections?|\bsecs?\b\.?)"
NUMBER = r"(?<![\w.,₹-])(\d{1,3})(?:\s?-?\s?([A-Za-z]{1,5}))?(?![A-Za-z\d])((?:\s?\([0-9A-Za-z]{1,6}\))*)"
# "u/s 24", and the rest of a list: "sections 54, 54F and 56", "u/s 139/142".
AFTER_WORD = re.compile(rf"{WORD}\s*(?P<first>\d)", re.I)
TOKEN = re.compile(NUMBER)
AFTER_WORD_TOKEN = re.compile(NUMBER.replace(r"(?<![\w.,₹-])", ""))
JOIN = re.compile(r"\s*(?:,\s*(?:and\s|or\s)?|/|&|\band\b|\bor\b)\s*", re.I)
# "80CCD1B", as people type 80CCD(1B).
TYPED_JOINED = re.compile(r"\b(80CCD)(\d[A-Za-z]?)\b", re.I)
# These numbers name something else: "Form 16", "Rule 2B", "GSTR-9A".
NOT_A_SECTION = re.compile(r"(?:\bforms?(?: no\.?)?|\brules?|\bGSTR|\bITR|\barticles?|\bflat|\bblock)[\s-]*$", re.I)
OTHER_LAW = re.compile(
    r"\s*(?:compan(?:y|ies)\b|(?:(?:of|under|in)\s+)?(?:the\s+)?(?:[A-Z]?GST|companies|negotiable|NI act|IPC|"
    r"indian penal|bharatiya|BNS|CrPC|FEMA|foreign exchange|LLP|limited liability|customs|"
    r"wealth.tax|black money|benami|PMLA|contract act|registration act|stamp)\b)", re.I)
SAYS_OLD = re.compile(r"\b1961\b|\b(?:old|earlier|previous|erstwhile) (?:income.tax )?(?:act|law|section)", re.I)
SAYS_NEW = re.compile(r"\b(?:act|rules),? 202[56]\b|\b2025 act\b|\bnew (?:income.tax )?(?:act|law|section)", re.I)
# Codes on TDS forms for the two halves of old section 194J.
SAME_AS = {"194JA": "194J", "194JB": "194J"}
SHOWN = 6  # section 11 became 20 sections; a list that long helps nobody


class Found(NamedTuple):
    """An old section named in a question, and its (new provision, table row) places."""

    old: str
    places: tuple[tuple[str, str], ...]
    also_new: str = ""  # the 2025 Act's own section with this number, if it may be meant


def _join(names: list[str]) -> str:
    if len(names) > SHOWN:
        names = [*names[:SHOWN], f"{len(names) - SHOWN} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _written(places: Iterable[tuple[str, str]]) -> str:
    """"sections 185 and 189", "Schedule III (rows 12 and 13)"."""
    sections, schedules = [], defaultdict(list)
    for new, row in places:
        if new.startswith("section "):
            sections.append(new.split()[1])
        else:
            schedules[new] += [row] if row else []
    parts = [f"section{'s' * (len(sections) > 1)} {_join(sections)}"] if sections else []
    for name, rows in schedules.items():
        parts.append(f"{name} (row{'s' * (len(rows) > 1)} {_join(rows)})" if rows else name)
    return " and ".join(parts) if len(parts) < 3 else ", ".join(parts)


def parent_id(place: str) -> str:
    """"section 123" and "Schedule III" the way chunks name them."""
    kind, number = place.split()
    return f"act_2025:{number}" if kind == "section" else f"act_2025:schedule-{number}"


class OldSections:
    """The table, by old number. `new_numbers` are the 2025 Act's own sections."""

    def __init__(self, rows: Iterable[tuple[str, str, str]], new_numbers: Iterable[str]) -> None:
        self.new_numbers = set(new_numbers)
        self.table: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.names: dict[str, str] = {}
        for old, new, row in rows:
            self.table[old.lower()].append((new, row))
            self.names[old.lower()] = old

    @classmethod
    def load(cls, path: str | Path, documents: Iterable) -> "OldSections":
        path = Path(path)
        if not path.exists():
            raise RuntimeError(f"{path} is missing, so old section numbers cannot be looked "
                               "up. Build it: uv run python scripts/build_mapping.py")
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [(r["old"], r["new"], r["row"]) for r in csv.DictReader(handle)]
        return cls(rows, {str(d.metadata["number"]) for d in documents
                          if d.metadata["parent_id"].startswith("act_2025:")
                          and d.metadata["kind"] == "section"})

    def look_up(self, number: str) -> tuple[str, tuple[tuple[str, str], ...]] | None:
        """The table's entry for this number: itself, else its parts (10(14) has only
        10(14)(i) and (ii)), else the section above it (24(b) has only 24)."""
        key = number.lower()
        if key in self.table:
            return self.names[key], tuple(self.table[key])
        parts = [place for old, places in self.table.items()
                 if old.startswith(f"{key}(") for place in places]
        if parts:
            return number, tuple(dict.fromkeys(parts))
        # Section 10 was a list of unrelated exemptions, so "10(38)" is not "10".
        while "(" in key:
            key = key[:key.rindex("(")]
            if key in self.table and key != "10":
                return self.names[key], tuple(self.table[key])
        return None

    def _numbers(self, question: str) -> list[str]:
        """Every number in the question written as a section."""
        spans: dict[int, tuple[int, str]] = {}

        def keep(match: re.Match, named: bool) -> bool:
            digits, letters, clauses = match[1], match[2] or "", re.sub(r"\s", "", match[3])
            bare = not letters and not clauses
            typed = match[0][len(digits):len(digits) + 1]
            if letters and typed not in letters:  # "80 C" or "194-IA"
                known = named and letters.lower() != "a" and (digits + letters).lower() in self.table
                if typed.isspace() and not letters.isupper() and not known:
                    # "section 54 of": the word after a number is not part of it.
                    match = re.compile(r"(\d+)()()").match(question, match.start())
                    letters, clauses, bare = "", "", True
            if not named and (bare or int(digits) < 10 and letters):
                return False
            number = digits + letters.upper() + clauses
            if OTHER_LAW.match(question, match.end()):
                return False
            spans[match.start()] = (match.end(), SAME_AS.get(number, number))
            return True

        for word in AFTER_WORD.finditer(question):
            at, plural = word.start("first"), "s" in word[0].lower()[4:]
            while (token := AFTER_WORD_TOKEN.match(question, at)) and keep(token, True):
                end = spans[at][0]
                join = JOIN.match(question, end)
                if not join or not (plural or "/" in join[0]):
                    break
                at = join.end()
        for token in TOKEN.finditer(question):
            if token.start() not in spans and not NOT_A_SECTION.search(question[:token.start()]):
                keep(token, False)
        return list(dict.fromkeys(number for _, (_, number) in sorted(spans.items())))

    def find(self, question: str) -> list[Found]:
        """The old sections this question names. A number both Acts use ("section 54")
        is taken as old, with the new one noted, unless the question says which Act."""
        question = TYPED_JOINED.sub(r"\1(\2)", question)
        old, new = SAYS_OLD.search(question), SAYS_NEW.search(question)
        found: dict[str, Found] = {}
        for number in self._numbers(question):
            entry = self.look_up(number)
            both = re.match(r"\d+[A-Z]*", number)[0]
            both = both if both in self.new_numbers else ""
            if not entry or (both and new and not old):
                continue
            if old or (f"section {both}", "") in entry[1]:
                both = ""  # section 2 is still section 2
            found.setdefault(entry[0], Found(*entry, both))
        return list(found.values())


def notes(found: Iterable[Found]) -> list[str]:
    """One sentence for each old section, for the reader. The models are not told: a note
    made them refuse good questions, or answer ones about the old Act."""
    lines = []
    for f in found:
        line = f"Section {f.old} of the 1961 Act is now {_written(f.places)} of the 2025 Act."
        if f.also_new:
            line += f" The 2025 Act also has its own section {f.also_new}."
        lines.append(line)
    return lines
