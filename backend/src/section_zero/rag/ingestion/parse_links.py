"""Find which provisions of the Act and Rules mention which others.

The hard part is not finding "section 5" but knowing whose section 5 it is:
"section 5 of the Banking Regulation Act" must never become a link to ours.
Anything followed by the name of another law is dropped, never guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from section_zero.rag.chunking.headers import parent_id

KIND = r"(?:sections?|rules?|Schedules?|Appendix|Appendices)"
# "80-IA" and "115JAA" are sections of the 1961 Act, so a number must end cleanly.
NUMBER = r"(?:\d{1,3}[A-Z]{0,3}|[IVX]+)(?![\w-])"
CLAUSE = r"\s?\([0-9A-Za-z]{1,5}\)"
# "(1)(a) or (b)" stays with the number before it.
CLAUSES = rf"(?:{CLAUSE})*(?:(?:,|,? ?\b(?:or|and|to)\b)\s?{CLAUSE.replace(chr(92) + 's?', '', 1)}(?:{CLAUSE})*)*"
# "[Table: Sl. No. 5(ii)]" or "(Table: Sl. No. 11)" or "[Note 1(g)]".
ROW = r"(?:\s?[\[(]\s?(?:Table|Note)(?:[^\[\]()]|\([^()]*\))*[\])])?"
REFERENCE = rf"{NUMBER}{CLAUSES}{ROW}"
JOIN = (
    r"(?:\s?,?\sread with\s|\sor the \w+ proviso to\s"
    r"|\s?,\s?(?:and\s|or\s)?|\s(?:and|or|to)\s)"
)
QUANTITY = r"(?!\s?(?:%|per cent|years?|months?|days?|lakh|crore|rupees|hundred|thousand))"
GROUP = re.compile(
    rf"(?<![\w-]){KIND}\s{REFERENCE}(?:{JOIN}(?:{KIND}\s)?{REFERENCE}{QUANTITY})*"
)
PART = re.compile(
    rf"(?P<join>{JOIN})?(?:(?P<kind>{KIND})\s)?(?P<number>{NUMBER})(?P<clauses>{CLAUSES})(?P<row>{ROW})"
)

LAW = r"(?:Act|Acts|Rules|Code|Sanhita|Adhiniyam|Regulations?|Ordinance|Order|Constitution|Scheme)"
OURS = re.compile(
    r"\s?,?\s?(?:of|to|in|under)\s(?:this Act|the Act\b|these rules|"
    r"the Income-tax Act, 2025|the Income-tax Rules, 2026)"
)
OTHER_LAW = re.compile(
    rf"\s?,?\s?(?:of|to|in|under)\s(?:"
    rf"(?:the\s)?(?:said|same|that|such|repealed|aforesaid|erstwhile)\s(?:[A-Z][\w-]*\s)?{LAW}"
    # A run of capitalised words ending in Act, Rules, Code...
    rf"|(?:the\s)?Income- ?tax Act, 1961"
    rf"|(?:the\s)?(?:(?:[A-Z(][^\s]*|of|and|the|for|in|to|other|with|by)\s){{0,20}}?{LAW}\b"
    rf")"
)

# Read by hand: the other law is named too far away for a pattern to be safe,
# e.g. "section 131(1) or a notice under section 142(1) of the ... Act, 1961".
NOT_OURS = {
    ("act_2025:66", "act_2025:3"),        # State Financial Corporations Act
    ("act_2025:247", "act_2025:131"),     # Income-tax Act, 1961
    ("act_2025:248", "act_2025:131"),
    ("act_2025:257", "act_2025:229"),     # Bharatiya Nyaya Sanhita
    ("act_2025:257", "act_2025:267"),
    ("act_2025:364", "act_2025:229"),
    ("act_2025:364", "act_2025:267"),
    ("act_2025:387", "act_2025:229"),
    ("act_2025:387", "act_2025:267"),
    ("act_2025:288", "act_2025:2"),       # Patents Act
    ("act_2025:375", "act_2025:256"),     # Income-tax Act, 1961
    ("act_2025:375", "act_2025:257"),
    ("act_2025:355", "act_2025:10"),
    ("act_2025:536", "act_2025:132"),
    ("act_2025:364", "act_2025:215"),     # Bharatiya Nagarik Suraksha Sanhita
    ("act_2025:387", "act_2025:215"),
    ("rules_2026:61", "act_2025:2"),      # National Trust ... Act
    ("rules_2026:199", "act_2025:9"),     # preventive detention law
    ("rules_2026:237", "act_2025:51"),    # Banking Regulation Act
}


@dataclass(frozen=True)
class Reference:
    """One provision named in a piece of text."""

    kind: str           # section, rule, schedule or appendix
    number: str         # "393", "281A", "III"
    clauses: str = ""   # "(1)(a)"
    rows: tuple[str, ...] = ()  # ("12", "13"), from [Table: Sl. Nos. 12 and 13]
    in_range: bool = False  # only implied, by "sections 26 to 54"
    mention: str = ""   # the words it was read from

    @property
    def number_slug(self) -> str:
        named = self.kind in ("schedule", "appendix")
        return f"{self.kind}-{self.number}" if named else self.number


def _kind(word: str) -> str:
    word = word.lower()
    return "appendix" if word.startswith("append") else word.rstrip("s")


def _rows(text: str) -> tuple[str, ...]:
    """The table rows named: "Sl. No. 5(ii)" is row 5, "Sl. Nos. 1 to 3" is three."""
    _, named, after = re.sub(r"\([^()]*\)", "", text.strip("[( )]")).partition("Sl. No")
    rows: list[str] = []
    for join, row in re.findall(r"(to )?\b(\d+[A-Z]?)\b", after if named else ""):
        if join and rows and rows[-1].isdigit() and row.isdigit():
            rows += [str(n) for n in range(int(rows[-1]) + 1, int(row))]
        rows.append(row)
    return tuple(rows)


def find_references(text: str, doc: str) -> list[Reference]:
    """Every provision of our own Act and Rules that this text names. The Act
    never cites the 2026 Rules, so a "rule" in it belongs to another law."""
    text = re.sub(r"\s+", " ", text)
    out: list[Reference] = []
    for group in GROUP.finditer(text):
        after = text[group.end():]
        if not OURS.match(after) and OTHER_LAW.match(after):
            continue
        kind, previous = "", None
        for part in PART.finditer(group.group(0)):
            kind = _kind(part["kind"]) if part["kind"] else kind
            roman = not part["number"][0].isdigit()
            if roman != (kind in ("schedule", "appendix")):
                previous = None
                continue
            if kind == "rule" and doc.startswith("act"):
                continue
            number = part["number"]
            if (part["join"] or "").strip() == "to" and previous and number.isdigit():
                for between in range(int(previous) + 1, int(number)):
                    out.append(Reference(kind, str(between), in_range=True, mention=group[0]))
            out.append(Reference(
                kind, number, part["clauses"].strip(), _rows(part["row"]), mention=group[0]
            ))
            previous = number if number.isdigit() else None
    return out


def _target(reference: Reference) -> str:
    in_rules = reference.kind in ("rule", "appendix")
    return f"{'rules_2026' if in_rules else 'act_2025'}:{reference.number_slug}"


def build_links(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Links between records, and references that match no record. A link found
    in a heading says what the whole provision is for, so it is marked."""
    known = {parent_id(record) for record in records}
    links: dict[tuple, dict] = {}
    unused = set(NOT_OURS)
    unmatched: list[dict] = []
    for record in records:
        source = parent_id(record)
        heading = f"{record.get('heading') or ''} {record.get('see_section') or ''}"
        for where, text in (("heading", heading), ("text", record["text"])):
            for ref in find_references(text, record["doc"]):
                target = _target(ref)
                row = {
                    "from": source, "to": target, "where": where, "clauses": ref.clauses,
                    "rows": list(ref.rows), "in_range": ref.in_range, "mention": ref.mention,
                }
                if (source, target) in NOT_OURS:
                    unused.discard((source, target))
                    continue
                if target not in known:
                    unmatched.append(row)
                elif target != source:
                    links.setdefault((source, target, where, ref.clauses, ref.rows), row)
    present = {source for source, _ in unused} & known
    if present:
        raise ValueError(f"NOT_OURS entries that no longer match, re-read them: {sorted(present)}")
    return list(links.values()), unmatched
