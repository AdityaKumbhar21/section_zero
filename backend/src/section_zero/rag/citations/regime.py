"""Stops one mistake the meaning check keeps passing: calling the option in section
202(4) a choice to join the new tax regime. The new regime applies by itself (202(1));
the option is to leave it. Narrow on purpose: one fixed fact, so code can judge it.
"""

from __future__ import annotations

import re

_NEW = r"(?:the |a )?(?:default )?new (?:income[- ])?(?:tax )?regime"
JOINING = re.compile(
    rf"\bopt(?:s|ed|ing)? (?:for|into|in to) {_NEW}"
    rf"|\boptions? (?:for|of|to (?:opt for|opt into|choose|select|join|use|adopt|enter|"
    rf"move (?:in)?to|switch to|be taxed under)) {_NEW}"
    rf"|\b(?:choos(?:e|es|ing)|chose|chosen|select(?:s|ed|ing)?) {_NEW}", re.I)
# "You do not need to opt for the new regime" is right.
NOT_NEEDED = re.compile(r"\b(?:not (?:need|have|required)|no need|without|nobody|no one)\b[^.;]{0,40}$", re.I)

REASON = ("wrong way round: the new tax regime applies by itself under section 202(1), and the "
          "only option, in section 202(4), is to leave it for the old one")


def wrong_way_round(statement: str) -> bool:
    """Whether the statement says a person opts in to the new regime."""
    return any(not NOT_NEEDED.search(statement[:m.start()]) for m in JOINING.finditer(statement))
