"""The shape of an answer: what the model must return, and what we show."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["answered", "not_covered", "advice"]
# Why sound statements are held back when the first one, the direct answer, fails.
DIRECT_ANSWER_FAILED = "the direct answer failed a check"


class Quote(BaseModel):
    source: int = Field(description="Number of the source, as printed in [brackets]")
    quote: str = Field(description="Words copied exactly from that source, 5 to 40 words")


class DraftClaim(BaseModel):
    text: str = Field(description="One statement in plain language")
    quotes: list[Quote] = Field(description="The source text that proves the statement")


class Draft(BaseModel):
    """What the model returns, before any of it has been checked."""

    status: Status
    claims: list[DraftClaim] = Field(description="Empty unless status is answered")


class Citation(BaseModel):
    """A quote found in the source it names, with where to read it."""

    label: str
    quote: str
    chunk_id: str
    parent_id: str
    source_url: str
    pdf_pages: list[int]


class Claim(BaseModel):
    text: str
    citations: list[Citation]


class Removed(BaseModel):
    """A statement left out of the answer, and why. Kept for logs and scoring."""

    text: str
    quotes: list[str]
    reason: str


class Answer(BaseModel):
    """What the reader sees, plus what was left out."""

    question: str
    status: Status | Literal["unverified"]
    claims: list[Claim] = []
    removed: list[Removed] = []
    # Set only when a first answer failed its checks and a second was written.
    first_try: list[Removed] = []
    # Where the old sections named in the question are now. Written by code, not the model.
    old_sections: list[str] = []
    message: str = ""
    model: str = ""
