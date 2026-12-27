"""Question in, checked answer out: search, write, check, and rewrite once if it fails."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.prompt_values import PromptValue

from section_zero.core.config import Settings
from section_zero.rag.citations.check import check
from section_zero.rag.citations.meaning import check_meaning
from section_zero.rag.generation.prompt import PROMPT, number_sources, retry_prompt
from section_zero.rag.retrieval.search import within_budget
from section_zero.schemas.answer import Answer, Claim, Draft, Removed

MESSAGES = {
    "answered": "Applies to income from 1 April 2026. General information, not tax advice.",
    "not_covered": "The Income-tax Act, 2025 and Rules, 2026 text I found does not cover this.",
    "advice": "I can explain what the law says, but not advise on your own case or work out "
              "your tax. A chartered accountant can.",
    "unverified": "I found related provisions but could not confirm an answer against their text.",
}

# The model often refuses "should I switch to the new regime?" despite the prompt.
REGIME_NOT_ADVICE = (
    'a question about choosing between the tax regimes is "answered", by explaining how they '
    'differ without picking one. Keep "advice" only if it asks for something else, such as '
    "working out their tax")


@dataclass
class Pipeline:
    """Holds the search and the models, so tests can pass in fakes for all."""

    retriever: Any
    writer: Any
    checker: Any
    model_name: str
    context_tokens: int
    extras: Any = None  # adds what the search results point to; see retrieval/extras.py

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pipeline":
        """The real thing: hybrid search over Qdrant, and Gemini."""
        from section_zero.rag.embeddings.gemini import build_embeddings
        from section_zero.rag.generation.gemini import build_checker, build_writer
        from section_zero.rag.retrieval import qdrant
        from section_zero.rag.retrieval.extras import Extras
        from section_zero.rag.retrieval.linked import load_heading_links
        from section_zero.rag.retrieval.documents import load_documents
        from section_zero.rag.retrieval.search import check_index_matches, hybrid_retriever

        documents = load_documents(settings.chunks_path)
        client = qdrant.build_client(settings)
        store = qdrant.build_store(client, settings, build_embeddings(settings))
        check_index_matches(store, documents, settings.collection)
        return cls(hybrid_retriever(documents, store), build_writer(settings),
                   build_checker(settings), settings.answer_model, settings.context_tokens,
                   Extras(store, documents, load_heading_links(settings.links_path)))

    def answer(self, question: str) -> Answer:
        """Raises if search or the model fails: an outage must not look like
        "the law does not cover this"."""
        sources = within_budget(self.retriever.invoke(question), self.context_tokens)
        if self.extras:
            sources = [*sources, *self.extras(question, sources)]
        prompt = PROMPT.invoke({"sources": number_sources(sources), "question": question})
        draft, first_try = self._write(prompt), []
        if draft.status == "advice" and re.search(r"\bregimes?\b", question, re.I):
            first_try = [Removed(text='Status "advice".', quotes=[], reason=REGIME_NOT_ADVICE)]
            draft = self._write(retry_prompt(prompt, draft, first_try))
        status, claims, removed = draft.status, [], []
        if status == "answered":
            claims, removed = self._check(draft, sources, question)
            if removed and not claims and not first_try:
                first_try = removed
                draft = self._write(retry_prompt(prompt, draft, first_try))
                # A second try that gives up shows no claims, so it stays "unverified":
                # the first try did find something, so "not covered" would mislead.
                claims, removed = self._check(draft, sources, question)
            status = "answered" if claims else "unverified"
        return Answer(question=question, status=status, claims=claims, removed=removed,
                      first_try=first_try, message=MESSAGES[status], model=self.model_name)

    def _write(self, prompt: PromptValue) -> Draft:
        reply = self.writer.invoke(prompt)
        if reply["parsed"] is None:
            raise RuntimeError(f"{self.model_name} returned a badly formed answer: "
                               f"{reply.get('parsing_error')}")
        return reply["parsed"]

    def _check(self, draft: Draft, sources: Sequence[Document],
               question: str) -> tuple[list[Claim], list[Removed]]:
        """All three checks: quotes and numbers by code, then meaning by a model."""
        if draft.status != "answered":
            return [], []
        claims, removed = check(draft, sources, question)
        claims, failed = check_meaning(self.checker, question, claims, sources)
        return claims, removed + failed
