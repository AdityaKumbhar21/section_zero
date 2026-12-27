"""The three searches to compare, each a LangChain retriever.

keyword = BM25Retriever, vector = Qdrant, hybrid = EnsembleRetriever.
"""


from __future__ import annotations

import re
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

# BM25Retriever splits on whitespace by default, which on legal text keeps
# "asset," and "(35)" as tokens. Those are the terms that must match.
WORD = re.compile(r"[a-z0-9]+")
RRF_C = 60
# Each half of the hybrid is asked for more than k: a chunk both searches rank
# 15th beats one only keyword search ranks 3rd, but only if both lists reach it.
HYBRID_DEPTH = 30
# Taxpayers rarely use the Act's words, so an equal say lets poor keyword
# results push good ones down. Chosen on the training questions.
KEYWORD_WEIGHT = 0.1


def tokenize(text: str) -> list[str]:
    """Split into lowercase alphanumeric words, so "(35)" matches "35".
    Given to BM25Retriever, whose default split on spaces keeps punctuation
    attached and so misses the clause and section numbers that matter most."""
    return WORD.findall(text.lower())


def keyword_retriever(documents: Sequence[Document], k: int = 10) -> BaseRetriever:
    """Word-matching search over these documents, returning the top k. Built in
    memory from the documents themselves, so it needs no index and no API key."""
    from langchain_community.retrievers import BM25Retriever

    retriever = BM25Retriever.from_documents(list(documents), preprocess_func=tokenize)
    retriever.k = k
    return retriever


def vector_retriever(store, k: int = 10) -> BaseRetriever:
    """Meaning-based search over the Qdrant collection, returning the k nearest
    chunks. Requires the index to have been built first."""
    return store.as_retriever(search_kwargs={"k": k})


def hybrid_retriever(
    documents: Sequence[Document],
    store,
    k: int = 10,
    *,
    keyword_weight: float = KEYWORD_WEIGHT,
) -> BaseRetriever:
    """Word matching and meaning search merged by rank fusion. Each is asked for
    HYBRID_DEPTH results, not k, so a chunk both rank modestly can still beat one
    that only a single search ranks highly."""
    from langchain_classic.retrievers import EnsembleRetriever

    return EnsembleRetriever(
        retrievers=[
            keyword_retriever(documents, k=max(HYBRID_DEPTH, k)),
            vector_retriever(store, k=max(HYBRID_DEPTH, k)),
        ],
        weights=[keyword_weight, 1 - keyword_weight],
        c=RRF_C,
        id_key="chunk_id",
    )


def within_budget(documents: Sequence[Document], budget: int) -> list[Document]:
    """The results, in order, that fit in this many tokens."""
    kept, used = [], 0
    for document in documents:
        used += int(document.metadata.get("n_tokens") or 0)
        if used > budget:
            break
        kept.append(document)
    return kept


def check_index_matches(store, documents: Sequence[Document], collection: str) -> None:
    """Raise if the collection is empty, or holds a different number of chunks
    than this file. Scoring a file the index was not built from would read as
    bad retrieval rather than as the setup mistake it is."""
    # Without this, a setup mistake looks exactly like bad retrieval.
    count = store.client.count(collection, exact=True).count
    if count == 0:
        raise RuntimeError(
            f"Qdrant collection {collection!r} is empty. "
            f"Run scripts/build_index.py first."
        )
    if abs(count - len(documents)) > max(1, len(documents) // 100):
        raise RuntimeError(
            f"collection {collection!r} holds {count} points but this chunks "
            f"file has {len(documents)}. The index was built from a different "
            f"file, so scoring this one against it would be meaningless. "
            f"Rebuild with --chunks pointing at this file, or index it into "
            f"its own --collection."
        )
