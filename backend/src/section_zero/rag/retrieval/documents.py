"""Chunks on disk to LangChain Documents.

page_content is embed_text (breadcrumb + body); the rest becomes metadata.
"""


from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

# Not kept in metadata: it is page_content, so storing it twice is waste.
SKIP = frozenset({"embed_text"})

# Qdrant point ids must be an unsigned integer or a UUID, and ours look like
# "act_2025:2:(35)". uuid5 maps one to the other the same way every run.
NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def point_id(chunk_id: str) -> str:
    """Turn a chunk id like "act_2025:2:(35)" into a UUID, because Qdrant
    accepts only integers or UUIDs. The same input always gives the same
    UUID, so re-indexing a chunk overwrites it rather than duplicating it."""
    return str(uuid.uuid5(NAMESPACE, chunk_id))


def uuid_key(document) -> str:
    """The id index() files a document under: a UUID derived from its text.
    Editing the text yields a different id, which is how a rebuild knows the
    chunk needs re-embedding. index()'s own encoders return Qdrant-invalid hex."""
    # Derived from the text, so a changed chunk gets a new id and the stale
    # one is cleaned up; same text always gives the same id.
    return str(uuid.uuid5(NAMESPACE, document.page_content))


def to_document(chunk: dict) -> Document:
    """One chunk from the file to a Document: the breadcrumb-plus-body text
    becomes page_content, everything else becomes metadata. Raises if
    chunk_id, parent_id or the text is missing."""
    chunk_id = str(chunk.get("chunk_id") or "")
    if not chunk_id:
        raise ValueError(f"chunk without a chunk_id: {chunk!r}")
    if not chunk.get("parent_id"):
        # index() needs this to delete a record's old chunks when re-chunked.
        raise ValueError(f"chunk without a parent_id: {chunk_id}")
    text = chunk.get("embed_text") or chunk.get("text") or ""
    if not text.strip():
        raise ValueError(f"chunk with no text: {chunk_id}")
    return Document(
        id=point_id(chunk_id),
        page_content=text,
        metadata={k: v for k, v in chunk.items() if k not in SKIP},
    )


def load_documents(path: str | Path, *, docs: Iterable[str] | None = None) -> list[Document]:
    """Read chunks.jsonl into Documents, keeping only those whose `doc` field
    is in `docs` when given. Raises on a repeated chunk_id, which would other-
    wise silently overwrite one chunk with another."""
    wanted = set(docs) if docs else None
    out: list[Document] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if wanted is not None and chunk.get("doc") not in wanted:
                continue
            document = to_document(chunk)
            if document.id in seen:
                raise ValueError(f"duplicate chunk_id in the chunks file: {document.id}")
            seen.add(str(document.id))
            out.append(document)
    return out
