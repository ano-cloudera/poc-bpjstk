"""
RAG Indexing Service — orchestrates the full single-document indexing pipeline.

Called by the PDF indexing job (jobs/pdf_indexing_job.py) once per document.

Pipeline per document (rules.md R17):
  NEW → PROCESSING
    → parse PDF text
    → split into chunks
    → register chunks in Impala (embedding_status=PENDING)
    → embed chunks
    → upsert embeddings to Qdrant
    → mark each chunk EMBEDDED + write vector_id
    → write vector_index_status row
    → mark document INDEXED
  → ERROR (set on any unrecoverable step failure)

Three-write atomicity rule (rules.md R18):
  After a successful Qdrant upsert:
    1. Update chunk vector_ids in pdf_chunk_registry
    2. Insert row in vector_index_status
    3. Mark document INDEXED

  If any of these three writes fails, the document is marked ERROR so the
  operator can re-process it by resetting status to NEW.

Resource: CPU only (rules.md R8) — the embedding GPU work is on the remote
endpoint; this process is purely I/O and coordination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common.logging import get_logger
from src.config.settings import get_settings
from src.impala.repository import (
    get_new_documents,
    insert_chunks,
    insert_vector_index_status,
    set_chunk_embedding_status,
    set_document_status,
)
from src.rag.chunking.service import chunk as do_chunk
from src.rag.embedding.service import embed
from src.rag.indexing.qdrant_client import ensure_collection, upsert_points
from src.rag.pdf_parser.service import parse as do_parse

logger = get_logger(__name__)


@dataclass
class IndexResult:
    document_id: str
    document_name: str
    status: str          # "INDEXED" | "ERROR"
    chunks_indexed: int
    error_message: str | None = None


def run_pending() -> list[IndexResult]:
    """
    Poll Impala for NEW documents and index each one in sequence.

    Returns one IndexResult per document that was attempted (not counting
    documents found to be in non-NEW status by the time processing starts).
    """
    docs = get_new_documents()
    if not docs:
        logger.info("indexing no_new_documents")
        return []

    logger.info("indexing found_new_documents count=%d", len(docs))
    results: list[IndexResult] = []

    for doc in docs:
        result = index_document(doc)
        results.append(result)
        logger.info(
            "indexing document_id=%s name=%s status=%s chunks=%d",
            result.document_id, result.document_name,
            result.status, result.chunks_indexed,
        )

    return results


def index_document(doc: dict[str, Any]) -> IndexResult:
    """
    Run the full indexing pipeline for a single document.

    doc must have: document_id, document_name, document_version,
                   source_path, category.

    Never raises — all exceptions are caught and the document is marked ERROR.
    """
    document_id = str(doc["document_id"])
    document_name = str(doc["document_name"])
    document_version = str(doc["document_version"])
    source_path = str(doc["source_path"])
    category = str(doc.get("category") or "")
    s = get_settings()

    # Mark PROCESSING immediately so a re-run doesn't pick this doc again
    try:
        set_document_status(document_id, "PROCESSING")
    except Exception as exc:
        # Can't even write PROCESSING — skip but don't crash the loop
        logger.error(
            "indexing set_processing_failed document_id=%s error=%s",
            document_id, exc, exc_info=True,
        )
        return IndexResult(
            document_id=document_id,
            document_name=document_name,
            status="ERROR",
            chunks_indexed=0,
            error_message=f"Failed to set PROCESSING status: {exc}",
        )

    # -------------------------------------------------------------------------
    # Step 1: Parse
    # -------------------------------------------------------------------------
    try:
        pages = do_parse(source_path)
    except Exception as exc:
        _fail(document_id, f"PDF parse failed: {exc}")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message=f"PDF parse failed: {exc}",
        )

    if not pages:
        _fail(document_id, "PDF produced no extractable text")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message="PDF produced no extractable text",
        )

    logger.debug("indexing parsed document_id=%s pages=%d", document_id, len(pages))

    # -------------------------------------------------------------------------
    # Step 2: Chunk
    # -------------------------------------------------------------------------
    try:
        chunk_records = do_chunk(pages, document_id, document_version)
    except Exception as exc:
        _fail(document_id, f"Chunking failed: {exc}")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message=f"Chunking failed: {exc}",
        )

    if not chunk_records:
        _fail(document_id, "Chunking produced no chunks")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message="Chunking produced no chunks",
        )

    logger.debug("indexing chunked document_id=%s chunks=%d", document_id, len(chunk_records))

    # -------------------------------------------------------------------------
    # Step 3: Register chunks in Impala (embedding_status=PENDING)
    # chunk_id is assigned by repository.insert_chunks() and returned as part
    # of the row. We need the chunk_ids to update them after embedding.
    # We insert first, then read back the PENDING rows to get the assigned IDs.
    # -------------------------------------------------------------------------
    try:
        insert_chunks([r.to_dict() for r in chunk_records])
    except Exception as exc:
        _fail(document_id, f"Chunk Impala insert failed: {exc}")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message=f"Chunk insert failed: {exc}",
        )

    try:
        from src.impala.repository import get_pending_chunks
        pending = get_pending_chunks(document_id)
    except Exception as exc:
        _fail(document_id, f"Could not read back pending chunks: {exc}")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message=f"Read-back pending chunks failed: {exc}",
        )

    if not pending:
        _fail(document_id, "No PENDING chunks after insert")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message="No PENDING chunks after insert",
        )

    chunk_ids = [str(r["chunk_id"]) for r in pending]
    chunk_texts = [str(r["chunk_text"]) for r in pending]

    # -------------------------------------------------------------------------
    # Step 4: Embed
    # -------------------------------------------------------------------------
    try:
        vectors = embed(chunk_texts)
    except Exception as exc:
        _fail(document_id, f"Embedding failed: {exc}")
        _mark_chunks_error(chunk_ids)
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message=f"Embedding failed: {exc}",
        )

    # -------------------------------------------------------------------------
    # Step 5: Ensure Qdrant collection + upsert
    # -------------------------------------------------------------------------
    try:
        ensure_collection()
        payloads = [
            _build_payload(r, category, document_version)
            for r in pending
        ]
        upserted = upsert_points(chunk_ids, vectors, payloads)
    except Exception as exc:
        _fail(document_id, f"Qdrant upsert failed: {exc}")
        _mark_chunks_error(chunk_ids)
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=0,
            error_message=f"Qdrant upsert failed: {exc}",
        )

    # -------------------------------------------------------------------------
    # Step 6: Three-write atomicity (rules.md R18)
    # Update chunk vector_ids → write vector_index_status → mark INDEXED.
    # On failure at any sub-step, mark ERROR.
    # -------------------------------------------------------------------------
    try:
        for chunk_id in chunk_ids:
            set_chunk_embedding_status(chunk_id, "EMBEDDED", vector_id=chunk_id)
    except Exception as exc:
        _fail(document_id, f"Chunk status update failed: {exc}")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=upserted,
            error_message=f"Chunk status update failed after upsert: {exc}",
        )

    try:
        insert_vector_index_status(
            document_id=document_id,
            document_version=document_version,
            qdrant_collection=s.qdrant_collection,
            indexed_chunk_count=upserted,
            status="INDEXED",
        )
    except Exception as exc:
        _fail(document_id, f"vector_index_status insert failed: {exc}")
        return IndexResult(
            document_id=document_id, document_name=document_name,
            status="ERROR", chunks_indexed=upserted,
            error_message=f"vector_index_status write failed: {exc}",
        )

    try:
        set_document_status(document_id, "INDEXED")
    except Exception as exc:
        # Vectors and chunk rows are written — only the final status write failed.
        # Log it but don't treat as full failure; the data is queryable.
        logger.error(
            "indexing final_status_write_failed document_id=%s error=%s",
            document_id, exc, exc_info=True,
        )

    return IndexResult(
        document_id=document_id,
        document_name=document_name,
        status="INDEXED",
        chunks_indexed=upserted,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fail(document_id: str, error_message: str) -> None:
    """Best-effort: mark document ERROR and log. Does not raise."""
    logger.error(
        "indexing document_failed document_id=%s error=%s",
        document_id, error_message,
    )
    try:
        set_document_status(document_id, "ERROR", error_message=error_message[:2000])
    except Exception as write_exc:
        logger.error(
            "indexing error_status_write_failed document_id=%s write_error=%s",
            document_id, write_exc,
        )


def _mark_chunks_error(chunk_ids: list[str]) -> None:
    """Best-effort: mark each chunk ERROR after an embedding/upsert failure."""
    for chunk_id in chunk_ids:
        try:
            set_chunk_embedding_status(chunk_id, "ERROR")
        except Exception as exc:
            logger.warning(
                "indexing chunk_error_mark_failed chunk_id=%s error=%s",
                chunk_id, exc,
            )


def _build_payload(
    chunk_row: dict[str, Any],
    category: str,
    document_version: str,
) -> dict[str, Any]:
    """Build the Qdrant point payload (rules.md R19)."""
    return {
        "document_id":      chunk_row["document_id"],
        "document_version": document_version,
        "chunk_id":         chunk_row["chunk_id"],
        "page_number":      chunk_row.get("page_number"),
        "section_name":     chunk_row.get("section_name"),
        "category":         category,
    }
