"""Question in, checked answer out: search, write, check quotes, check meaning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from section_zero.core.config import Settings
from section_zero.rag.citations.check import check
from section_zero.rag.citations.meaning import check_meaning
from section_zero.rag.generation.prompt import PROMPT, number_sources
from section_zero.rag.retrieval.search import within_budget
from section_zero.schemas.answer import Answer

MESSAGES = {
    "answered": "Applies to income from 1 April 2026. General information, not tax advice.",
    "not_covered": "The Income-tax Act, 2025 and Rules, 2026 text I found does not cover this.",
    "advice": "I can explain what the law says, but not advise on your own case or work out "
              "your tax. A chartered accountant can.",
    "unverified": "I found related provisions but could not confirm an answer against their text.",
}


@dataclass
class Pipeline:
    """Holds the search and the models, so tests can pass in fakes for all."""

    retriever: Any
    writer: Any
    checker: Any
    model_name: str
    context_tokens: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pipeline":
        """The real thing: hybrid search over Qdrant, and Gemini."""
        from section_zero.rag.embeddings.gemini import build_embeddings
        from section_zero.rag.generation.gemini import build_checker, build_writer
        from section_zero.rag.retrieval import qdrant
        from section_zero.rag.retrieval.documents import load_documents
        from section_zero.rag.retrieval.search import check_index_matches, hybrid_retriever

        documents = load_documents(settings.chunks_path)
        client = qdrant.build_client(settings)
        store = qdrant.build_store(client, settings, build_embeddings(settings))
        check_index_matches(store, documents, settings.collection)
        return cls(hybrid_retriever(documents, store), build_writer(settings),
                   build_checker(settings), settings.answer_model, settings.context_tokens)

    def answer(self, question: str) -> Answer:
        """Raises if search or the model fails: an outage must not look like
        "the law does not cover this"."""
        sources = within_budget(self.retriever.invoke(question), self.context_tokens)
        prompt = PROMPT.invoke({"sources": number_sources(sources), "question": question})
        reply = self.writer.invoke(prompt)
        draft = reply["parsed"]
        if draft is None:
            raise RuntimeError(f"{self.model_name} returned a badly formed answer: "
                               f"{reply.get('parsing_error')}")

        status, claims, removed = draft.status, [], []
        if status == "answered":
            claims, removed = check(draft, sources, question)
            claims, failed = check_meaning(self.checker, question, claims, sources)
            removed += failed
            status = "answered" if claims else "unverified"
        return Answer(question=question, status=status, claims=claims, removed=removed,
                      message=MESSAGES[status], model=self.model_name)
