"""Honest quotes the check once rejected for a missing space, and fakes it must not let in."""

import pytest

from section_zero.rag.citations.check import is_in

LAW = ("No person shall receive an amount of Rs. 200000 or more\u2014\n(a) in aggregate from a "
       "person in a day; or\n(b) in respect of a single transaction; or\n(c) in respect of "
       "transactions relating to one event, except through\u2014\n(i) an account payee cheque; or\n"
       "(ii) account payee bank draft.")


@pytest.mark.parametrize("quote", [
    "Rs. 200000 or more\u2014(a) in aggregate from a person in a day; or(b) in respect of a single transaction; or",
    "No person shall receive an amount of Rs. 200000 or more\u2014(b) in respect of a single transaction; or",
    "an amount of Rs. 200000 or more--in respect of a single transaction",
    "except through\u2014(i) an account payee cheque; or(ii) account payee bank draft.",
])
def test_an_honest_quote_passes(quote):
    assert is_in(quote, LAW)


@pytest.mark.parametrize("quote", [
    "Rs. 300000 or more\u2014(a) in aggregate from a person in a day; or(b) in respect of a single transaction",
    "No person shall receive an amount in respect of a single transaction; or",
    "Rs. 200000 or more\u2014(b) in respect of a single cash transaction; or",
    "in respect of a single transaction--an amount of Rs. 200000 or more",
])
def test_a_changed_quote_still_fails(quote):
    assert not is_in(quote, LAW)
