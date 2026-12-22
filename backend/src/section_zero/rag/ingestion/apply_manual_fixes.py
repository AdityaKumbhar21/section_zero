"""
Apply manual_fixes.json to the parsed JSONL files.

Run it after every parse:
    uv run python parse_act_pdf.py ACT.pdf
    uv run python parse_rules_pdf.py RULES.pdf
    uv run python apply_manual_fixes.py

It is safe to run more than once: a fix whose formula is already in the text
is skipped. Any fix that cannot find its anchor is reported, so you notice if
a re-parse changed the text.
"""

import hashlib
import json
import re
from pathlib import Path

FIXES = Path("data/manual_fixes.json")
PARSED = Path("data/parsed")


def loose(text: str) -> str:
    """Regex for `text` that ignores differences in whitespace and line breaks."""
    return r"\s+".join(re.escape(part) for part in text.split())


def apply_fix(rec: dict, fix: dict) -> str:
    text = rec["text"]
    if "find_regex" in fix:
        if fix["replace"] in text:
            return "already applied"
        new, n = re.subn(fix["find_regex"], fix["replace"], text, count=1)
        if n == 0:
            return "NOT FOUND"
        rec["text"] = new
        return "fixed"

    first_line = fix["insert"].splitlines()[0]
    matches = list(re.finditer(loose(fix["after"]), text))
    k = fix.get("occurrence", 1)
    if len(matches) < k:
        return f"NOT FOUND (anchor matched {len(matches)} time(s))"
    end = matches[k - 1].end()
    # Already applied = the formula sits right after THIS anchor (the same
    # formula can legitimately appear twice, e.g. section 73 Sl. Nos. 11 and 14).
    if text[end:].lstrip().startswith(first_line):
        return "already applied"
    rec["text"] = text[:end] + "\n" + fix["insert"] + "\n" + text[end:].lstrip("\n ")
    return "fixed"


def main() -> None:
    fixes = json.loads(FIXES.read_text(encoding="utf-8"))
    for doc in ("act_2025", "rules_2026"):
        path = PARSED / f"{doc}.jsonl"
        if not path.exists():
            print(f"skip {doc}: {path} not found")
            continue
        records = [json.loads(line) for line in path.open(encoding="utf-8")]
        by_number = {}
        for r in records:
            by_number.setdefault(r["number"], r)

        print(f"\n== {doc} ==")
        for fix in fixes.get(doc, []):
            rec = by_number.get(fix["number"])
            if rec is None:
                print(f"  {fix['number']:>4}: NO SUCH RECORD")
                continue
            status = apply_fix(rec, fix)
            if status == "fixed":
                rec["formula_fixed"] = True
                rec["content_hash"] = hashlib.sha256(rec["text"].encode("utf-8")).hexdigest()
            print(f"  {fix['number']:>4}: {status}  ({fix['note']})")

        with path.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()