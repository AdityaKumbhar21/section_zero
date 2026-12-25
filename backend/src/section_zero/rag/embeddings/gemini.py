"""Gemini embeddings.

Model choice: gemini-embedding-001, not gemini-embedding-2.

Reason, and it is a correctness reason rather than a quality one. Given a list
of texts, gemini-embedding-001 returns one vector per text. gemini-embedding-2
returns a *single combined* vector for the whole list unless each text is
wrapped in its own Content object -- so the obvious call silently produces one
averaged vector instead of N, and an index built that way is wrong in a way no
error message reports. gemini-embedding-001 also takes the task as a checked
field (task_type) rather than a text prefix that fails quietly when mistyped.

The model name is a setting, and every chunk carries a content_hash, so moving
to gemini-embedding-2 later is a config change plus a re-index -- worth doing
as a measured comparison, not as an assumption. The count check below stays
either way.

Docs: https://aistudio.google.com/docs/embeddings
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Sequence

from section_zero.core.config import NATIVE_DIMENSIONS, Settings
from section_zero.rag.embeddings.base import l2_normalize
from section_zero.rag.embeddings.throttle import RateLimiter

# What the text is for. Gemini returns different numbers for the same words
# depending on this, and using the wrong one quietly costs accuracy:
# a question and the passage answering it must be embedded as a pair.
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"

RETRY_CODES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6
BASE_DELAY = 2.0
MAX_DELAY = 90.0


def _status_code(error: BaseException) -> int | None:
    """Pull an HTTP status out of whatever the SDK raised."""
    for attr in ("code", "status_code"):
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value
    text = str(error)
    for code in RETRY_CODES:
        if str(code) in text:
            return code
    return None


def is_retryable(error: BaseException) -> bool:
    """Rate limits and server faults are worth retrying; bad keys are not."""
    code = _status_code(error)
    if code is not None:
        return code in RETRY_CODES
    return any(
        word in str(error).lower()
        for word in ("rate limit", "resource exhausted", "unavailable", "timeout")
    )


def backoff_delay(attempt: int, *, jitter: Callable[[], float] = random.random) -> float:
    """Wait longer after each failure, with a little randomness.

    The randomness matters when several batches fail at once: without it they
    all retry at the same instant and trip the limit again.
    """
    delay = min(MAX_DELAY, BASE_DELAY * (2**attempt))
    return delay * (0.5 + 0.5 * jitter())


class GeminiEmbedder:
    """Calls the Gemini embedding API, paced and retried."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self._settings = settings
        self._sleep = sleep
        self._limiter = limiter or RateLimiter(
            tokens_per_minute=settings.tokens_per_minute,
            requests_per_minute=settings.requests_per_minute,
        )
        # Built on first use, not here: --dry-run needs the model's name and
        # size to print the plan, but sends nothing and so needs no key.
        self._given_client = client
        self._lazy_client: Any | None = None

        # Only the native size comes back already scaled to length 1.
        self._needs_normalizing = (
            self.dimensions != NATIVE_DIMENSIONS
            and settings.embedding_model.startswith("gemini-embedding-001")
        )

    @property
    def _client(self) -> Any:
        if self._given_client is not None:
            return self._given_client
        if self._lazy_client is None:
            from google import genai  # imported here so tests need no SDK

            self._lazy_client = genai.Client(api_key=self._settings.require_key())
        return self._lazy_client

    def _config(self, task_type: str) -> Any:
        from google.genai import types

        return types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.dimensions,
        )

    def _call(self, texts: Sequence[str], task_type: str, tokens: int) -> list[list[float]]:
        last: BaseException | None = None
        for attempt in range(MAX_ATTEMPTS):
            self._limiter.acquire(tokens)
            try:
                result = self._client.models.embed_content(
                    model=self.name,
                    contents=list(texts),
                    config=self._config(task_type),
                )
            except BaseException as error:  # noqa: BLE001 - re-raised below
                if not is_retryable(error) or attempt == MAX_ATTEMPTS - 1:
                    raise
                last = error
                self._sleep(backoff_delay(attempt))
                continue

            vectors = [list(item.values) for item in result.embeddings]
            # The guard that matters. If the API ever returns a different
            # number of vectors than texts sent, the mapping from chunk to
            # vector is wrong and the whole index is quietly corrupt.
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"{self.name} returned {len(vectors)} vectors for "
                    f"{len(texts)} texts; refusing to guess the pairing"
                )
            for vector in vectors:
                if len(vector) != self.dimensions:
                    raise RuntimeError(
                        f"{self.name} returned a {len(vector)}-number vector, "
                        f"expected {self.dimensions}"
                    )
            if self._needs_normalizing:
                vectors = [l2_normalize(v) for v in vectors]
            return vectors
        raise RuntimeError(f"embedding failed after {MAX_ATTEMPTS} attempts") from last

    def embed_documents(
        self, texts: Sequence[str], *, tokens: int | None = None
    ) -> list[list[float]]:
        if not texts:
            return []
        cost = tokens if tokens is not None else sum(len(t) // 4 for t in texts)
        return self._call(texts, TASK_DOCUMENT, cost)

    def embed_query(self, text: str) -> list[float]:
        return self._call([text], TASK_QUERY, max(1, len(text) // 4))[0]
