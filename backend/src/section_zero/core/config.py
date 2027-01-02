"""Settings for the index, search and answer steps.

Values come from the environment (a .env file is loaded if present), so no
secret is ever written into the repository. Everything has a default except
the API key, which has none on purpose: a missing key must fail loudly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Load .env if python-dotenv is installed; it is optional so tests and CI
# can set plain environment variables instead.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


# gemini-embedding-001 returns 3072 numbers per text by default and supports
# truncation to 768 or 1536 (Matryoshka training). Below 3072 the vector must
# be normalised by hand -- see gemini.py.
DEFAULT_MODEL = "gemini-embedding-001"
DEFAULT_DIMENSIONS = 3072
NATIVE_DIMENSIONS = 3072

# Conservative free-tier guesses. Google no longer publishes embedding limits
# on the rate-limits page, so these are deliberately low and overridable; the
# client also backs off on a 429 regardless of what these say.
DEFAULT_TPM = 24_000      # tokens per minute; the free cap is 30,000
DEFAULT_RPM = 90          # requests per minute

# Smaller requests finish the build sooner, which is not obvious. The cap is
# on tokens a minute, so total time is fixed at 643,859 / 28,000 = 23 minutes
# -- but only if the requests divide evenly into the minute. The first build
# used 18,000-token requests: two would breach 28,000, so it sent one a minute
# and reached just 18,000 tokens/min, taking 37 minutes. At 9,000 tokens it
# fits three a minute (27,000) and lands near the floor instead.
DEFAULT_BATCH_TOKENS = 9_000
DEFAULT_BATCH_TEXTS = 25   # ~9,000 tokens at the corpus average of 346

# The model that writes answers, and how much law text it is given. At 6,000
# tokens search finds 99.4% of one-place taxpayer answers (docs/PLAN.md).
DEFAULT_ANSWER_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CONTEXT_TOKENS = 6_000
# On real forum questions, medium made 70 of 98 key points and low 51 (docs/PLAN.md).
DEFAULT_ANSWER_THINKING = "medium"
DEFAULT_CHECK_THINKING = "low"


@dataclass(frozen=True)
class Settings:
    """Everything the pipeline needs to know."""

    gemini_api_key: str = ""
    embedding_model: str = DEFAULT_MODEL
    embedding_dimensions: int = DEFAULT_DIMENSIONS

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    collection: str = "section_zero"

    tokens_per_minute: int = DEFAULT_TPM
    requests_per_minute: int = DEFAULT_RPM
    batch_texts: int = DEFAULT_BATCH_TEXTS
    batch_tokens: int = DEFAULT_BATCH_TOKENS

    answer_model: str = DEFAULT_ANSWER_MODEL
    answer_thinking: str = DEFAULT_ANSWER_THINKING
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    check_model: str = DEFAULT_ANSWER_MODEL
    check_thinking: str = DEFAULT_CHECK_THINKING

    chunks_path: Path = Path("data/chunks/chunks.jsonl")
    links_path: Path = Path("data/parsed/links.jsonl")  # from scripts/build_links.py
    mapping_path: Path = Path("data/mappings/sections.csv")  # from scripts/build_mapping.py

    @classmethod
    def from_env(cls) -> "Settings":
        def num(name: str, default: int) -> int:
            raw = os.getenv(name)
            return int(raw) if raw else default

        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL),
            embedding_dimensions=num("EMBEDDING_DIMENSIONS", DEFAULT_DIMENSIONS),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
            collection=os.getenv("QDRANT_COLLECTION", "section_zero"),
            tokens_per_minute=num("EMBEDDING_TPM", DEFAULT_TPM),
            requests_per_minute=num("EMBEDDING_RPM", DEFAULT_RPM),
            batch_texts=num("EMBEDDING_BATCH_TEXTS", DEFAULT_BATCH_TEXTS),
            batch_tokens=num("EMBEDDING_BATCH_TOKENS", DEFAULT_BATCH_TOKENS),
            answer_model=os.getenv("ANSWER_MODEL") or DEFAULT_ANSWER_MODEL,
            answer_thinking=os.getenv("ANSWER_THINKING") or DEFAULT_ANSWER_THINKING,
            context_tokens=num("ANSWER_CONTEXT_TOKENS", DEFAULT_CONTEXT_TOKENS),
            check_model=os.getenv("CHECK_MODEL") or DEFAULT_ANSWER_MODEL,
            check_thinking=os.getenv("CHECK_THINKING") or DEFAULT_CHECK_THINKING,
        )

    def require_key(self) -> str:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a key from Google AI Studio "
                "and put it in backend/.env as GEMINI_API_KEY=... "
                "(see .env.example)."
            )
        return self.gemini_api_key
