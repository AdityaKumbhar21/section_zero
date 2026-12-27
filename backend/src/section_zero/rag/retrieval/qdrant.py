"""The Qdrant vector store as a LangChain component.

QdrantVectorStore nests metadata, so filters read `metadata.doc`.
"""


from __future__ import annotations

from langchain_core.embeddings import Embeddings

from section_zero.core.config import Settings
from section_zero.rag.retrieval.documents import uuid_key

# Fields worth an index, so a filtered search does not scan every point.
INDEXED_FIELDS = (
    "metadata.doc",
    "metadata.kind",
    "metadata.number",
    "metadata.parent_id",
    "metadata.chunk_type",
    "metadata.chunk_id",
)


def build_client(settings: Settings):
    """Connect to Qdrant at the configured URL. The API key is only used by
    Qdrant Cloud; local Docker needs none, so an empty one sends no header."""
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=60,
    )


def ensure_collection(client, settings: Settings, *, recreate: bool = False) -> bool:
    """Create the collection at the configured vector size and index the
    filterable fields; returns True if it was created, False if already there.
    Raises if an existing collection stores a different vector size."""
    # A size mismatch would surface as nonsense results, not an error, so
    # reusing a collection built for a different vector size is refused.
    from qdrant_client import models

    name = settings.collection
    size = settings.embedding_dimensions

    if client.collection_exists(name) and recreate:
        client.delete_collection(name)

    if client.collection_exists(name):
        current = client.get_collection(name).config.params.vectors.size
        if current != size:
            raise RuntimeError(
                f"collection {name!r} stores {current}-number vectors but this "
                f"build makes {size}-number ones. Rebuild with --recreate, or "
                f"use a different --collection."
            )
        return False

    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
    )
    for field in INDEXED_FIELDS:
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    return True


def refresh_metadata(client, name: str, documents) -> int:
    """Rewrite stored metadata that differs from the chunks file, leaving the
    vectors alone. index() skips chunks whose text is unchanged, so an edited
    footnote would otherwise stay stale. Returns how many were rewritten."""
    wanted = {uuid_key(d): d.metadata for d in documents}
    stale, offset = [], None
    while True:
        points, offset = client.scroll(name, limit=500, offset=offset, with_payload=True)
        for point in points:
            metadata = wanted.get(str(point.id))
            if metadata is not None and point.payload.get("metadata") != metadata:
                stale.append((point.id, {**point.payload, "metadata": metadata}))
        if offset is None:
            break
    for point_id, payload in stale:
        client.overwrite_payload(name, payload=payload, points=[point_id])
    return len(stale)


def build_store(client, settings: Settings, embeddings: Embeddings):
    """Open the vector store over our collection. `embeddings` is used both to
    embed chunks on write and to embed questions on search."""
    from langchain_qdrant import QdrantVectorStore

    return QdrantVectorStore(
        client=client,
        collection_name=settings.collection,
        embedding=embeddings,
    )
