"""The Gemini chat models that write and check answers, as LangChain components."""

from __future__ import annotations

from section_zero.core.config import Settings
from section_zero.rag.citations.meaning import Verdicts
from section_zero.schemas.answer import Draft

TIMEOUT_SECONDS = 60


def _model(settings: Settings, name: str, schema, thinking: str):
    """A model that returns `schema`. include_raw reports a badly formed reply
    instead of raising, and keeps the token counts."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = ChatGoogleGenerativeAI(
        model=name,
        google_api_key=settings.require_key(),
        thinking_level=thinking,
        max_retries=2,
        timeout=TIMEOUT_SECONDS,
    )
    return model.with_structured_output(schema, method="json_schema", include_raw=True)


def build_writer(settings: Settings):
    """The model that drafts the answer."""
    return _model(settings, settings.answer_model, Draft, settings.answer_thinking)


def build_checker(settings: Settings):
    """The model that compares each statement with the law. Low and medium
    thinking scored the same on evals/claims.jsonl, so it uses the faster one."""
    return _model(settings, settings.check_model, Verdicts, settings.check_thinking)
