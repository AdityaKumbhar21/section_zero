"""Third check: is every number in a statement also in the law it cites?

A model once wrote "twelve lakh one thousand" for Rs. 1200001, over a genuine quote,
and the meaning check passed it. Comparing numbers is work for code.
"""

from __future__ import annotations

import re

ONES = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split(), 1)}
TENS = {w: n * 10 for n, w in enumerate(
    "ten twenty thirty forty fifty sixty seventy eighty ninety".split(), 1)}
UNITS = {"thousand": 10**3, "lakh": 10**5, "crore": 10**7}
# "third" is left out: "a third party" is not a number.
ORDINALS = {"tenth": 10, "eleventh": 11, "twelfth": 12, "fifteenth": 15, "twentieth": 20,
            "thirtieth": 30}
# Only after a ten, as in "thirty-first".
LAST_PART = {w: n for n, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth".split(), 1)}

_ONE = "|".join(sorted(ONES, key=len, reverse=True))
_TEN = "|".join(TENS)
_SMALL = rf"(?:(?:{_TEN})[- ](?:{_ONE})|{_ONE}|{_TEN})"
_WORDS = rf"(?:(?:{_SMALL}) hundred(?: (?:and )?(?:{_SMALL}))?|{_SMALL})"
_UNIT = r"(?:thousand|lakh|crore)s?"
# "twelve lakh fifty thousand", "1.5 lakh", "twelve lakh one", "thirty".
AMOUNT = re.compile(
    rf"\b(?:(?:\d+(?:\.\d+)?|{_WORDS}) {_UNIT}\b(?: (?:and )?(?:\d+|{_WORDS}) {_UNIT}\b)*"
    rf"(?: (?:and )?{_WORDS}\b)?|{_WORDS}\b)")
# "one" is often not a number ("one of them"), so alone it counts only before these.
COUNTED = re.compile(r"\s*(?:%|(?:calendar |tax |financial )?(?:year|month|day|journey))")

# What the prompt itself tells the model, so no source has to say it.
KNOWN = re.compile(r"\b(?:1(?:st)? (?:of )?april,? 2026|april 1,? 2026"
                   r"|income-tax (?:act|rules),? (?:1961|2025|2026))\b", re.I)


def _small(words: str) -> int:
    """The value of "forty-five" or "two hundred and ten"."""
    total = 0
    for word in re.findall(r"[a-z]+", words):
        if word == "hundred":
            total *= 100
        else:
            total += ONES.get(word) or TENS.get(word, 0)
    return total


def _value(amount: str) -> str:
    total, rest = 0.0, amount
    for number, unit in re.findall(rf"(\d+(?:\.\d+)?|{_WORDS}) ({_UNIT})", amount):
        count = float(number) if number[0].isdigit() else _small(number)
        total += count * UNITS[unit.rstrip("s")]
        rest = rest[rest.index(unit) + len(unit):]
    return str(round(total + _small(rest)))


def in_digits(text: str) -> str:
    """Lower case, with every amount as plain digits: "Rs. 1.5 lakh", "₹1,50,000" and
    "one lakh fifty thousand" all become 150000, and "ten per cent" becomes 10%."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    text = re.sub(r"\s*\b(?:per cent|percent)\b", "%", re.sub(r"\s+", " ", text))
    text = re.sub(rf"\b({_TEN})[- ]({'|'.join(LAST_PART)})\b",
                  lambda m: f"{TENS[m[1]] + LAST_PART[m[2]]}th", text)
    text = re.sub(r"\b(?:" + "|".join(ORDINALS) + r")\b", lambda m: f"{ORDINALS[m[0]]}th", text)

    def digits(match: re.Match) -> str:
        if match[0] == "one" and not COUNTED.match(text, match.end()):
            return match[0]
        return _value(match[0])

    return AMOUNT.sub(digits, text)


def numbers(text: str) -> set[str]:
    """Every number in the text, so that 30, 30.0 and "thirty" are the same."""
    return {f"{float(n):.10g}" if float(n) < 10**9 else str(int(float(n)))
            for n in re.findall(r"\d+(?:\.\d+)?", in_digits(text))}


def unsupported_numbers(statement: str, *texts: str) -> set[str]:
    """The statement's numbers that none of the texts contain."""
    return numbers(KNOWN.sub(" ", statement)) - set().union(*map(numbers, texts))
