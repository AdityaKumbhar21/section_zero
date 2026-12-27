"""The Gemini chat model that writes answers, as a LangChain component."""

from __future__ import annotations

from section_zero.core.config import Settings
from section_zero.schemas.answer import Draft

TIMEOUT_SECONDS = 60


def build_writer(settings: Settings):
    """A model that returns a Draft. include_raw keeps the token counts, and
    reports a badly formed reply instead of raising."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = ChatGoogleGenerativeAI(
        model=settings.answer_model,
        google_api_key=settings.require_key(),
        thinking_level="low",
        max_retries=2,
        timeout=TIMEOUT_SECONDS,
    )
    return model.with_structured_output(Draft, method="json_schema", include_raw=True)
