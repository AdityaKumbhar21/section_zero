"""The embedding interface, and the pure logic for grouping texts into requests.

Nothing here talks to a network. The chunker injects its token counter the
same way; this module follows that pattern so the index build can be tested
end to end without an API key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into vectors.

    Two methods, not one, because a query and a document are embedded
    differently: Gemini is told which of the two it is being given, and the
    numbers it returns differ as a result.
    """

    name: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """One vector for a search question."""
        ...


@dataclass
class Batch:
    """One API request: the texts it carries and what they cost."""

    indices: list[int] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    tokens: int = 0

    def __len__(self) -> int:
        return len(self.texts)


def plan_batches(
    texts: Sequence[str],
    token_counts: Sequence[int],
    *,
    max_texts: int,
    max_tokens: int,
) -> list[Batch]:
    """Group texts into requests that respect both caps.

    A text larger than max_tokens still gets its own request rather than being
    dropped: the API decides whether it is too big, we do not silently skip it.
    """
    if len(texts) != len(token_counts):
        raise ValueError(
            f"texts and token_counts differ: {len(texts)} vs {len(token_counts)}"
        )
    if max_texts < 1:
        raise ValueError("max_texts must be at least 1")
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")

    batches: list[Batch] = []
    current = Batch()
    for i, (text, cost) in enumerate(zip(texts, token_counts)):
        too_many = len(current) >= max_texts
        too_big = current.tokens + cost > max_tokens
        if current and (too_many or too_big):
            batches.append(current)
            current = Batch()
        current.indices.append(i)
        current.texts.append(text)
        current.tokens += cost
    if current:
        batches.append(current)
    return batches


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Scale a vector to length 1.

    gemini-embedding-001 only returns unit-length vectors at its native 3072
    numbers. Ask for 768 or 1536 and it truncates without rescaling, which
    breaks cosine distance, so we rescale here. The docs say to do this.
    """
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return list(vector)
    return [v / norm for v in vector]
