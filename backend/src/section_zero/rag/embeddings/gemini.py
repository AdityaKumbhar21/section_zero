"""The Gemini embedding model as a LangChain component.

Why gemini-embedding-001, and why pacing is by tokens: see docs/PLAN.md.
"""

from __future__ import annotations

import random
import re
import time

from langchain_core.embeddings import Embeddings
from langchain_core.rate_limiters import InMemoryRateLimiter

from section_zero.core.config import Settings

# The free tier's cap is 30,000 tokens a minute; settings stay under it.
RETRY_DELAY = re.compile(r"retry in ([\d.]+)s")
MAX_ATTEMPTS = 6

# Tokens one permission slip buys. Small, because a slip is indivisible: at
# 9,000 a 20-token question would wait as long as a full batch.
SLIP_TOKENS = 1_000


def pace(settings: Settings) -> InMemoryRateLimiter:
    """Build the rate limiter, where one permission slip buys SLIP_TOKENS of
    embedding and a caller takes as many as its batch costs. Refills at
    tokens_per_minute / SLIP_TOKENS per minute: 24 a minute at the defaults."""
    # max_bucket_size=1 stops it banking allowance and firing a burst, which
    # is what trips a per-minute cap.
    per_minute = max(1.0, settings.tokens_per_minute / SLIP_TOKENS)
    return InMemoryRateLimiter(
        requests_per_second=per_minute / 60.0,
        check_every_n_seconds=0.5,
        max_bucket_size=1,
    )


def wait_for(error: BaseException, attempt: int) -> float:
    """Seconds to wait before retrying a refused request. Google usually states
    the exact delay in the error ("retry in 50.78s"); without it, back off from
    2s doubling to 90s, with jitter so parallel retries do not collide."""
    match = RETRY_DELAY.search(str(error))
    if match:
        return float(match.group(1)) + 1.0
    return min(90.0, 2.0 * 2**attempt) * (0.5 + 0.5 * random.random())


def is_rate_limit(error: BaseException) -> bool:
    """True if this error is a quota refusal, which waiting fixes. False for a
    bad key or a malformed request, where retrying only wastes attempts."""
    text = str(error).lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text

RECENT_QUESTIONS = 100


class PacedEmbeddings(Embeddings):
    """Wraps an embedding model so each call waits for its token cost first and
    quota refusals are retried. Returns exactly what the wrapped model returns,
    so its per-method task-type defaults still apply."""

    def __init__(self, inner: Embeddings, settings: Settings) -> None:
        self.inner = inner
        self.settings = settings
        self.limiter = pace(settings)
        self._count = None
        self._recent: dict[str, list[float]] = {}  # latest questions, already embedded

    def _tokens(self, texts: list[str]) -> int:
        """Total tokens across these texts, using the same tiktoken counter the
        chunker measured with. Loaded on first use to keep imports cheap."""
        if self._count is None:
            from section_zero.rag.chunking.tokenizers import get_counter

            self._count = get_counter("tiktoken")
        return sum(self._count(t) for t in texts)

    def _hold(self, tokens: int) -> None:
        """Block until this batch may be sent, taking one slip per SLIP_TOKENS
        so a heavy batch waits longer than a light one."""
        # One slip per request would mis-price the work: a chunk is 28 tokens
        # or 700, so cost per request varies more than twentyfold.
        units = max(1, -(-tokens // SLIP_TOKENS))
        for _ in range(units):
            self.limiter.acquire()

    def _call(self, fn, texts: list[str], tokens: int):
        """Wait for `tokens` of allowance, run `fn`, and retry it on a quota
        refusal up to MAX_ATTEMPTS. Any other error is raised at once."""
        for attempt in range(MAX_ATTEMPTS):
            self._hold(tokens)
            try:
                return fn()
            except Exception as error:
                if not is_rate_limit(error) or attempt == MAX_ATTEMPTS - 1:
                    raise
                time.sleep(wait_for(error, attempt))
        raise RuntimeError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the order given."""
        return self._call(
            lambda: self.inner.embed_documents(texts), texts, self._tokens(texts)
        )

    def embed_query(self, text: str) -> list[float]:
        """One vector for a search question. Separate from embed_documents
        because Gemini places a question near the passages that answer it."""
        # One answer searches with the same question several times; pay for it once.
        if text not in self._recent:
            vector = self._call(lambda: self.inner.embed_query(text), [text], self._tokens([text]))
            while len(self._recent) >= RECENT_QUESTIONS:
                self._recent.pop(next(iter(self._recent)), None)
            self._recent[text] = vector
            return vector
        return self._recent[text]


def build_embeddings(settings: Settings, *, paced: bool = True) -> Embeddings:
    """The embedding model named in settings, wrapped in pacing and retries.
    Reads the API key and raises with instructions if it is unset. Pass
    paced=False for the bare model, which will be refused under load."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    model = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        output_dimensionality=settings.embedding_dimensions,
        google_api_key=settings.require_key(),
        # Left unset on purpose: embed_documents and embed_query each default
        # to the right task type, and setting it here would force one on both.
    )
    return PacedEmbeddings(model, settings) if paced else model
