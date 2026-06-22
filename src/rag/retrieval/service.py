"""
RAG Retrieval Service — SK-TS3 (search_regulation backing logic)

Performs semantic search over the Qdrant collection and enriches the raw
Qdrant results with document citation metadata from Impala.

Called by the RAG Tool service (src/tools/rag_tool/service.py).

Flow:
  1. Embed the query text (same provider cascade as indexing).
  2. Search Qdrant with optional category payload filter.
  3. Collect chunk_ids from the top-k results.
  4. Enrich via Impala JOIN (pdf_chunk_registry ⋈ pdf_document_registry)
     to get document_name, page_number, section_name, chunk_text, score.
  5. Return enriched chunks ordered by descending Qdrant similarity score.

Rules compliance:
  R13 — answer grounding: the returned chunks are the ONLY context injected
        into the LLM prompt; callers must not generate answers without them.
  R5  — Qdrant is the only vector store; this service never queries any other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common.logging import get_logger
from src.impala.repository import get_chunks_by_ids, get_rag_index_summary
from src.rag.embedding.service import embed
from src.rag.indexing.qdrant_client import search

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    document_version: str
    page_number: int
    section_name: str | None
    chunk_text: str
    category: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id":         self.chunk_id,
            "document_id":      self.document_id,
            "document_name":    self.document_name,
            "document_version": self.document_version,
            "page_number":      self.page_number,
            "section_name":     self.section_name,
            "chunk_text":       self.chunk_text,
            "category":         self.category,
            "score":            self.score,
        }


def retrieve(
    query: str,
    top_k: int = 5,
    category: str | None = None,
) -> list[RetrievedChunk]:
    """
    Semantic search over the Qdrant collection.

    Args:
        query:    Natural language query string to search against.
        top_k:    Maximum number of chunks to return.
        category: Optional Qdrant payload filter — restricts search to chunks
                  whose payload.category matches exactly.

    Returns:
        List of RetrievedChunk ordered by descending similarity score.
        Empty list if no results found or collection is empty.

    Raises:
        ValueError:       if query is blank.
        httpx.HTTPError:  on embedding endpoint failure (propagated).
        Exception:        on Qdrant connectivity failure (propagated).
    """
    query = query.strip()
    if not query:
        raise ValueError("query must not be blank.")

    # Step 1: embed the query
    query_vectors = embed([query])
    query_vector = query_vectors[0]

    logger.debug("retrieval query_embedded query_len=%d", len(query))

    # Step 2: Qdrant search
    filter_payload = {"category": category} if category else None
    raw_results = search(query_vector, top_k=top_k, filter_payload=filter_payload)

    if not raw_results:
        # Log index summary so operators can distinguish "no relevant chunks"
        # from "collection is empty / documents not indexed yet".
        try:
            summary = get_rag_index_summary()
            logger.info(
                "retrieval no_qdrant_results query=%r category=%s "
                "indexed_documents=%d embedded_chunks=%d",
                query[:80], category,
                summary["indexed_documents"], summary["embedded_chunks"],
            )
        except Exception:
            logger.info(
                "retrieval no_qdrant_results query=%r category=%s",
                query[:80], category,
            )
        return []

    logger.debug("retrieval qdrant_results=%d", len(raw_results))

    # Step 3: collect chunk_ids to enrich from Impala
    # raw_results[i]["chunk_id"] == the Qdrant point ID == chunk_id in Impala
    score_by_chunk: dict[str, float] = {
        r["chunk_id"]: r["score"] for r in raw_results
    }
    chunk_ids = list(score_by_chunk.keys())

    # Step 4: enrich from Impala
    try:
        impala_rows = get_chunks_by_ids(chunk_ids)
    except Exception as exc:
        logger.error(
            "retrieval impala_enrich_failed chunk_ids=%s error=%s",
            chunk_ids, exc, exc_info=True,
        )
        # Fall back to Qdrant payload data only (citation quality degrades)
        return _fallback_from_qdrant(raw_results)

    # Index Impala rows by chunk_id for O(1) lookup
    impala_by_id: dict[str, dict[str, Any]] = {
        str(row["chunk_id"]): row for row in impala_rows
    }

    # Step 5: build enriched results
    enriched: list[RetrievedChunk] = []
    for chunk_id in chunk_ids:
        score = score_by_chunk[chunk_id]
        row = impala_by_id.get(chunk_id)
        if row is None:
            # Chunk is in Qdrant but not in Impala — stale index entry; skip.
            logger.warning(
                "retrieval stale_chunk chunk_id=%s not_in_impala", chunk_id
            )
            continue
        enriched.append(RetrievedChunk(
            chunk_id=chunk_id,
            document_id=str(row.get("document_id", "")),
            document_name=str(row.get("document_name", "")),
            document_version=str(row.get("document_version", "")),
            page_number=int(row.get("page_number", 0)),
            section_name=row.get("section_name"),
            chunk_text=str(row.get("chunk_text", "")),
            category=str(row.get("category", "")),
            score=score,
        ))

    enriched.sort(key=lambda c: c.score, reverse=True)
    logger.info(
        "retrieval complete query=%r top_k=%d results=%d",
        query[:80], top_k, len(enriched),
    )
    return enriched


# ---------------------------------------------------------------------------
# Fallback: use Qdrant payload data when Impala is unreachable
# ---------------------------------------------------------------------------

def _fallback_from_qdrant(raw_results: list[dict[str, Any]]) -> list[RetrievedChunk]:
    """
    Build RetrievedChunk from Qdrant payload fields only.

    Citation quality is reduced (no chunk_text from Impala) but the search
    result list is still returned so the tool can surface partial context
    rather than failing completely.
    """
    chunks: list[RetrievedChunk] = []
    for r in raw_results:
        payload = r.get("payload") or {}
        chunks.append(RetrievedChunk(
            chunk_id=r["chunk_id"],
            document_id=str(payload.get("document_id", "")),
            document_name=str(payload.get("document_name", "")),
            document_version=str(payload.get("document_version", "")),
            page_number=int(payload.get("page_number", 0)),
            section_name=payload.get("section_name"),
            chunk_text="",   # not available from Qdrant payload
            category=str(payload.get("category", "")),
            score=r["score"],
        ))
    logger.warning(
        "retrieval using_qdrant_payload_fallback chunks=%d "
        "(chunk_text unavailable — Impala unreachable)",
        len(chunks),
    )
    return chunks
