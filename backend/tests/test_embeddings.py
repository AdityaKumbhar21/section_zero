"""Tests for the embedding step. No API key, no network, no sleeping."""

from __future__ import annotations

import pytest

from section_zero.core.config import Settings
from section_zero.rag.embeddings.base import Batch, l2_normalize, plan_batches
from section_zero.rag.embeddings.fake import FakeEmbedder
from section_zero.rag.embeddings.gemini import (
    GeminiEmbedder,
    backoff_delay,
    is_retryable,
)
from section_zero.rag.embeddings.throttle import RateLimiter


# ---------------------------------------------------------------- batching

def test_batches_respect_the_text_count_cap():
    texts = ["a"] * 10
    batches = plan_batches(texts, [1] * 10, max_texts=3, max_tokens=1000)
    assert [len(b) for b in batches] == [3, 3, 3, 1]


def test_batches_respect_the_token_cap():
    batches = plan_batches(["a", "b", "c"], [400, 400, 400], max_texts=100, max_tokens=700)
    assert [b.tokens for b in batches] == [400, 400, 400]


def test_batches_keep_every_text_exactly_once_and_in_order():
    texts = [f"t{i}" for i in range(25)]
    batches = plan_batches(texts, [100] * 25, max_texts=4, max_tokens=250)
    seen = [i for b in batches for i in b.indices]
    assert seen == list(range(25))


def test_an_oversized_text_still_gets_a_request():
    batches = plan_batches(["huge"], [5000], max_texts=10, max_tokens=100)
    assert len(batches) == 1 and batches[0].tokens == 5000


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError, match="differ"):
        plan_batches(["a", "b"], [1], max_texts=5, max_tokens=5)


# ----------------------------------------------------------- normalisation

def test_normalize_gives_unit_length():
    out = l2_normalize([3.0, 4.0])
    assert out == pytest.approx([0.6, 0.8])


def test_normalize_leaves_an_all_zero_vector_alone():
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


# ---------------------------------------------------------------- throttle

class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def limiter(clock: Clock, tpm: int = 1000, rpm: int = 10) -> RateLimiter:
    return RateLimiter(
        tokens_per_minute=tpm,
        requests_per_minute=rpm,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )


def test_under_the_limit_nothing_waits():
    clock = Clock()
    rl = limiter(clock)
    for _ in range(5):
        assert rl.acquire(100) == 0.0
    assert clock.slept == []


def test_exceeding_tokens_per_minute_waits_for_the_window():
    clock = Clock()
    rl = limiter(clock, tpm=1000)
    rl.acquire(900)
    waited = rl.acquire(200)
    assert waited == pytest.approx(60.0)


def test_exceeding_requests_per_minute_waits():
    clock = Clock()
    rl = limiter(clock, tpm=10_000, rpm=3)
    for _ in range(3):
        rl.acquire(1)
    assert rl.acquire(1) == pytest.approx(60.0)


def test_the_window_slides_so_old_requests_stop_counting():
    clock = Clock()
    rl = limiter(clock, tpm=1000)
    rl.acquire(900)
    clock.now += 61.0
    assert rl.acquire(900) == 0.0


def test_one_request_over_the_whole_limit_is_sent_rather_than_hanging():
    clock = Clock()
    rl = limiter(clock, tpm=500)
    assert rl.acquire(5000) == 0.0


# ------------------------------------------------------------------ retry

@pytest.mark.parametrize("code", [429, 500, 503])
def test_rate_limits_and_server_faults_are_retried(code):
    error = RuntimeError("boom")
    error.code = code
    assert is_retryable(error)


def test_a_bad_key_is_not_retried():
    error = RuntimeError("API key not valid")
    error.code = 400
    assert not is_retryable(error)


def test_backoff_grows_and_stays_bounded():
    delays = [backoff_delay(i, jitter=lambda: 1.0) for i in range(8)]
    assert delays == sorted(delays)
    assert max(delays) <= 90.0
    assert delays[0] < delays[3]


# --------------------------------------------------------- the API wrapper

class StubResponse:
    def __init__(self, vectors):
        self.embeddings = [type("E", (), {"values": v})() for v in vectors]


class StubClient:
    """Stands in for genai.Client, recording what it was asked."""

    def __init__(self, behaviour):
        self.behaviour = list(behaviour)
        self.calls = []
        self.models = self

    def embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "n": len(contents), "config": config})
        step = self.behaviour.pop(0)
        if isinstance(step, BaseException):
            raise step
        return StubResponse(step)


def embedder(behaviour, dims=4, model="gemini-embedding-001"):
    settings = Settings(
        gemini_api_key="test",
        embedding_model=model,
        embedding_dimensions=dims,
    )
    return GeminiEmbedder(
        settings,
        client=StubClient(behaviour),
        limiter=RateLimiter(10**9, 10**9, monotonic=lambda: 0.0, sleep=lambda _s: None),
        sleep=lambda _s: None,
    )


def test_documents_come_back_in_order():
    vectors = [[1, 0, 0, 0], [0, 1, 0, 0]]
    out = embedder([vectors]).embed_documents(["a", "b"])
    assert out == [[1, 0, 0, 0], [0, 1, 0, 0]]


def test_a_wrong_number_of_vectors_is_an_error_not_a_guess():
    """The guard that stops a silently corrupt index."""
    emb = embedder([[[1, 0, 0, 0]]])
    with pytest.raises(RuntimeError, match="refusing to guess"):
        emb.embed_documents(["a", "b"])


def test_a_wrong_vector_size_is_an_error():
    emb = embedder([[[1, 0]]])
    with pytest.raises(RuntimeError, match="expected 4"):
        emb.embed_documents(["a"])


def test_a_rate_limit_is_retried_then_succeeds():
    error = RuntimeError("429 resource exhausted")
    error.code = 429
    emb = embedder([error, [[1, 0, 0, 0]]])
    assert emb.embed_documents(["a"]) == [[1, 0, 0, 0]]


def test_a_bad_key_fails_immediately():
    error = RuntimeError("API key not valid")
    error.code = 400
    emb = embedder([error])
    with pytest.raises(RuntimeError, match="not valid"):
        emb.embed_documents(["a"])


def test_queries_and_documents_use_different_task_types():
    emb = embedder([[[1, 0, 0, 0]], [[0, 1, 0, 0]]])
    emb.embed_documents(["a"])
    emb.embed_query("a")
    tasks = [c["config"].task_type for c in emb._client.calls]
    assert tasks == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def test_truncated_vectors_are_renormalised_for_001():
    """gemini-embedding-001 does not rescale below 3072; we must."""
    emb = embedder([[[3.0, 4.0, 0.0, 0.0]]], dims=4)
    out = emb.embed_documents(["a"])[0]
    assert sum(v * v for v in out) == pytest.approx(1.0)


def test_no_api_key_fails_with_a_useful_message():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        Settings().require_key()


# ------------------------------------------------------------ fake embedder

def test_the_fake_embedder_is_deterministic():
    fake = FakeEmbedder(dimensions=64)
    assert fake.embed_query("capital gains") == fake.embed_query("capital gains")


def test_the_fake_embedder_returns_one_unit_vector_per_text():
    fake = FakeEmbedder(dimensions=64)
    out = fake.embed_documents(["a b", "c d", "e f"])
    assert len(out) == 3
    for vector in out:
        assert len(vector) == 64
        assert sum(v * v for v in vector) == pytest.approx(1.0)


def test_building_the_embedder_needs_no_key_so_dry_run_works():
    """--dry-run prints the plan and sends nothing; it must not demand a key."""
    emb = GeminiEmbedder(Settings(gemini_api_key="", embedding_dimensions=3072))
    assert emb.dimensions == 3072 and emb.name == "gemini-embedding-001"
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        emb.embed_query("but using it does")
