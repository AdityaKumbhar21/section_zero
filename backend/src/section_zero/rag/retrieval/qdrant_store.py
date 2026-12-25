"""The Qdrant side: create the collection, read what is there, write, search.

Qdrant is the only place vectors live. There is no parallel file of vectors --
the vector store is the source of truth, and `sync.py` works out what needs
re-embedding by comparing hashes with what is already stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from section_zero.rag.retrieval.sync import payload_of, point_id

# Fields worth an index in Qdrant, so a filtered search ("only the Rules",
# "only section 67") does not scan every point.
INDEXED_FIELDS = ("doc", "kind", "number", "parent_id", "chunk_type")

SCROLL_PAGE = 512
UPSERT_PAGE = 128


def build_client(url: str, api_key: str = "", timeout: int = 60) -> Any:
    """Connect to Qdrant. Imported lazily so the module loads without the SDK."""
    from qdrant_client import QdrantClient

    return QdrantClient(url=url, api_key=api_key or None, timeout=timeout)


def ensure_collection(
    client: Any, name: str, dimensions: int, *, recreate: bool = False
) -> bool:
    """Create the collection if it is missing. Returns True if it was created.

    Refuses to silently reuse a collection built for a different vector size:
    that mismatch would otherwise surface as nonsense search results rather
    than as an error.
    """
    from qdrant_client import models

    exists = client.collection_exists(name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if exists:
        info = client.get_collection(name)
        current = info.config.params.vectors.size
        if current != dimensions:
            raise RuntimeError(
                f"collection {name!r} stores {current}-number vectors but this "
                f"build makes {dimensions}-number ones. Re-index with "
                f"--recreate, or use a different --collection."
            )
        return False

    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size=dimensions,
            distance=models.Distance.COSINE,
        ),
    )
    for field in INDEXED_FIELDS:
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    return True


def stored_hashes(client: Any, name: str) -> dict[str, str]:
    """chunk_id -> content_hash for everything already in the collection.

    This is what makes a failed run resumable and a re-index cheap, without
    keeping a copy of anything on disk.
    """
    if not client.collection_exists(name):
        return {}
    out: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=SCROLL_PAGE,
            offset=offset,
            with_payload=["chunk_id", "content_hash"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            if chunk_id:
                out[str(chunk_id)] = str(payload.get("content_hash") or "")
        if offset is None:
            break
    return out


def upsert(
    client: Any,
    name: str,
    chunks: Sequence[Mapping[str, Any]],
    vectors: Sequence[Sequence[float]],
) -> int:
    """Write chunks and their vectors. Insert if new, overwrite if present."""
    from qdrant_client import models

    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    points = [
        models.PointStruct(
            id=point_id(str(chunk["chunk_id"])),
            vector=list(vector),
            payload=payload_of(chunk),
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    for start in range(0, len(points), UPSERT_PAGE):
        client.upsert(collection_name=name, points=points[start : start + UPSERT_PAGE])
    return len(points)


def delete(client: Any, name: str, chunk_ids: Iterable[str]) -> int:
    """Remove chunks that no longer exist in the chunks file."""
    from qdrant_client import models

    ids = [point_id(c) for c in chunk_ids]
    if not ids:
        return 0
    client.delete(
        collection_name=name,
        points_selector=models.PointIdsList(points=ids),
    )
    return len(ids)


@dataclass
class Hit:
    """One search result."""

    chunk_id: str
    score: float
    payload: dict

    @property
    def text(self) -> str:
        return str(self.payload.get("text") or "")

    @property
    def header(self) -> str:
        return str(self.payload.get("header") or "")

    @property
    def citation(self) -> str:
        """How this chunk is cited: "Section 67(1)", "Schedule III".

        Schedules and appendices already carry their word in `number`
        ("Schedule III"), so the kind is only prefixed when it is missing.
        """
        kind = str(self.payload.get("kind") or "").strip()
        number = str(self.payload.get("number") or "").strip()
        path = str(self.payload.get("subsection_path") or "")
        label = number if number.lower().startswith(kind.lower()) else f"{kind.title()} {number}"
        return f"{label}{path}".strip()


def search(
    client: Any,
    name: str,
    vector: Sequence[float],
    *,
    limit: int = 10,
    where: Mapping[str, Any] | None = None,
) -> list[Hit]:
    """Nearest chunks to a question's vector, optionally filtered."""
    from qdrant_client import models

    query_filter = None
    if where:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(key=k, match=models.MatchValue(value=v))
                for k, v in where.items()
            ]
        )
    response = client.query_points(
        collection_name=name,
        query=list(vector),
        limit=limit,
        query_filter=query_filter,
        with_payload=True,
    )
    return [
        Hit(
            chunk_id=str((p.payload or {}).get("chunk_id") or ""),
            score=float(p.score),
            payload=dict(p.payload or {}),
        )
        for p in response.points
    ]
