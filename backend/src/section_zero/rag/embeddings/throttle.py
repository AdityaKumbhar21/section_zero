"""Stay under the free tier's per-minute limits.

The index build sends 643,859 tokens. At the free tier's ~30,000 tokens per
minute that is about 22 minutes, so the build is paced, not instant. The
limiter below is what does the pacing; without it the run dies at a 429 a few
seconds in.

Both the clock and the sleep are injected so the tests can run in microseconds
instead of minutes.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

WINDOW = 60.0  # seconds; Google's limits are per minute


@dataclass
class RateLimiter:
    """A sliding one-minute window over requests and tokens.

    Before each request it asks: would sending this now push either count over
    its limit in the last 60 seconds? If so it waits exactly long enough for
    the oldest entries to fall out of the window.
    """

    tokens_per_minute: int
    requests_per_minute: int
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _events: deque[tuple[float, int]] = field(default_factory=deque, repr=False)

    def _expire(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= WINDOW:
            self._events.popleft()

    def _used(self) -> tuple[int, int]:
        return len(self._events), sum(tokens for _, tokens in self._events)

    def wait_time(self, tokens: int) -> float:
        """Seconds to wait before a request carrying this many tokens."""
        now = self.monotonic()
        self._expire(now)
        requests, used = self._used()

        over_requests = requests + 1 > self.requests_per_minute
        over_tokens = used + tokens > self.tokens_per_minute
        if not (over_requests or over_tokens):
            return 0.0
        if not self._events:
            # One request alone exceeds the token limit. Waiting cannot help;
            # send it and let the API answer.
            return 0.0

        # Drop the oldest entries one at a time until there is room.
        requests_left, tokens_left = requests, used
        for stamp, cost in self._events:
            requests_left -= 1
            tokens_left -= cost
            room = (
                requests_left + 1 <= self.requests_per_minute
                and tokens_left + tokens <= self.tokens_per_minute
            )
            if room:
                return max(0.0, (stamp + WINDOW) - now)
        return max(0.0, (self._events[-1][0] + WINDOW) - now)

    def acquire(self, tokens: int) -> float:
        """Block until this request may be sent. Returns seconds waited."""
        waited = self.wait_time(tokens)
        if waited > 0:
            self.sleep(waited)
        self._events.append((self.monotonic(), tokens))
        return waited
