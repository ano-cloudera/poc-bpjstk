"""
RAG Qdrant Client — thin wrapper around the qdrant-client HTTP library.

Responsibilities:
  - Ensure the collection exists with the correct vector dimension and
    distance metric before the first upsert.
  - Upsert points in configurable batch sizes.
  - Perform a semantic similarity search given a query vector.
  - Expose a health check used by the indexing service.

All configuration (URL, collection name, vector dim) comes from settings.
No hardcoded values (rules.md R9).

Qdrant payload schema per point (rules.md R19):
  document_id, document_version, chunk_id, page_number, section_name, category

These payload fields enable filtered semantic search in the RAG Tool
(e.g., filter by category="operasional" or document_id for re-indexing).
"""

from __future__ import annotations

from typing import Any

from src.common.logging import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)

# Number of Qdrant points per upsert call — avoids oversized HTTP payloads.
_UPSERT_BATCH = 64


def ensure_collection() -> None:
    """
    Create the Qdrant collection if it does not already exist.

    Uses Cosine distance, which is standard for text embeddings produced by
    sentence-transformers models. Safe to call on every job run — is idempotent.

    Raises:
        Exception: propagated from qdrant-client on connection failure.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    s = get_settings()
    client = _get_client(s.qdrant_url)
    existing = [c.name for c in client.get_collections().collections]

    if s.qdrant_collection not in existing:
        client.create_collection(
            collection_name=s.qdrant_collection,
            vectors_config=VectorParams(size=s.qdrant_vector_dim, distance=Distance.COSINE),
        )
        logger.info(
            "qdrant collection_created name=%s dim=%d",
            s.qdrant_collection, s.qdrant_vector_dim,
        )
    else:
        logger.debug("qdrant collection_exists name=%s", s.qdrant_collection)


def upsert_points(
    chunk_ids: list[str],
    vectors: list[list[float]],
    payloads: list[dict[str, Any]],
) -> int:
    """
    Upsert (chunk_id, vector, payload) triples into the Qdrant collection.

    Args:
        chunk_ids: List of UUID strings used as Qdrant point IDs.
        vectors:   Embedding vectors — one per chunk_id.
        payloads:  Metadata dicts — one per chunk_id. Must include at minimum:
                   document_id, document_version, chunk_id, page_number,
                   section_name, category  (rules.md R19).

    Returns:
        Number of points successfully upserted.

    Raises:
        ValueError: if the three lists differ in length.
        Exception:  propagated from qdrant-client on upsert failure.
    """
    if not (len(chunk_ids) == len(vectors) == len(payloads)):
        raise ValueError(
            f"chunk_ids ({len(chunk_ids)}), vectors ({len(vectors)}), and "
            f"payloads ({len(payloads)}) must all have the same length."
        )
    if not chunk_ids:
        return 0

    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct

    s = get_settings()
    client = _get_client(s.qdrant_url)
    upserted = 0

    for batch_start in range(0, len(chunk_ids), _UPSERT_BATCH):
        end = batch_start + _UPSERT_BATCH
        points = [
            PointStruct(id=chunk_id, vector=vec, payload=payload)
            for chunk_id, vec, payload in zip(
                chunk_ids[batch_start:end],
                vectors[batch_start:end],
                payloads[batch_start:end],
            )
        ]
        client.upsert(collection_name=s.qdrant_collection, points=points)
        upserted += len(points)
        logger.debug(
            "qdrant upsert_batch batch_start=%d batch_size=%d",
            batch_start, len(points),
        )

    logger.info(
        "qdrant upsert_complete collection=%s total=%d",
        s.qdrant_collection, upserted,
    )
    return upserted


def search(
    query_vector: list[float],
    top_k: int = 5,
    filter_payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Perform a semantic similarity search against the Qdrant collection.

    Args:
        query_vector:   Embedded query vector (same dim as collection).
        top_k:          Maximum number of results to return.
        filter_payload: Optional Qdrant payload filter dict. Example:
                        {"category": "operasional"} restricts to that category.
                        Supports exact-match string filtering only for PoC.

    Returns:
        List of dicts with keys: chunk_id, score, payload.
        Ordered by descending similarity score.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    s = get_settings()
    client = _get_client(s.qdrant_url)

    qdrant_filter = None
    if filter_payload:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filter_payload.items()
        ]
        qdrant_filter = Filter(must=conditions)

    results = client.search(
        collection_name=s.qdrant_collection,
        query_vector=query_vector,
        query_filter=qdrant_filter,
        limit=top_k,
        with_payload=True,
    )

    return [
        {
            "chunk_id": str(r.id),
            "score": r.score,
            "payload": r.payload or {},
        }
        for r in results
    ]


def health_check() -> bool:
    """
    Return True if the Qdrant server is reachable and the collection exists.
    Returns False (does not raise) on any connectivity error.
    """
    try:
        from qdrant_client import QdrantClient
        s = get_settings()
        client = _get_client(s.qdrant_url)
        collections = [c.name for c in client.get_collections().collections]
        ok = s.qdrant_collection in collections
        logger.debug("qdrant health_check collection_found=%s", ok)
        return ok
    except Exception as exc:
        logger.warning("qdrant health_check failed error=%s", exc)
        return False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_client(url: str):
    from qdrant_client import QdrantClient
    return QdrantClient(url=url)
