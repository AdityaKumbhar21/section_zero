"""A stand-in embedder that needs no API key.

Not a toy: it is how the whole index path -- batching, pacing, Qdrant upsert,
search -- is tested without spending a token or depending on the network. It
hashes words into vector positions, so the same text always gives the same
vector and texts sharing words give similar ones. That is enough signal for a
smoke test to prove the plumbing works; it is not enough for real retrieval.
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

from section_zero.rag.embeddings.base import l2_normalize

WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Deterministic hashed bag-of-words vectors."""

    def __init__(self, dimensions: int = 256) -> None:
        self.name = "fake"
        self.dimensions = dimensions

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        words = WORD.findall(text.lower())
        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[slot] += sign
        if not any(vector):
            vector[0] = 1.0
        return l2_normalize(vector)

    def embed_documents(
        self, texts: Sequence[str], *, tokens: int | None = None
    ) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
