"""Token counters.

The chunker measures sizes with an injected counter rather than importing a
tokenizer directly, because the embedding model is not settled yet and because
neither Gemini nor Mistral ships a local tokenizer (Gemini only offers a
count_tokens API call, which is unusable per-chunk inside a splitter).

cl100k_base is the default *measuring stick*: local, free and deterministic. At
a 700-token target against embedding inputs of 2048 tokens (Gemini) or 8192
(Mistral, OpenAI), a 10% difference in counting is harmless. What matters is
that one run is measured consistently, so chunk sizes stay comparable across
the chunking experiments.
"""

from __future__ import annotations

import functools

from .models import TokenCounter


@functools.lru_cache(maxsize=4)
def _encoding(name: str):
    import tiktoken

    return tiktoken.get_encoding(name)


def tiktoken_counter(name: str = "cl100k_base") -> TokenCounter:
    enc = _encoding(name)
    return lambda text: len(enc.encode(text, disallowed_special=()))


def word_counter() -> TokenCounter:
    """Whitespace words. For tests: no download, no dependency."""
    return lambda text: len(text.split())


def char_counter(chars_per_token: int = 4) -> TokenCounter:
    """Crude ruler, no dependency. Legal English runs ~3.8 chars/token."""
    return lambda text: max(1, len(text) // chars_per_token)


def get_counter(name: str) -> TokenCounter:
    if name == "tiktoken":
        return tiktoken_counter()
    if name == "words":
        return word_counter()
    if name == "chars":
        return char_counter()
    raise ValueError(f"unknown tokenizer: {name!r} (tiktoken | words | chars)")
