"""
Domain-level Impala query functions used by CAI Jobs and Tool Server.

Each function wraps a concrete SQL query against a specific table.
All SQL is parameterised — no f-string interpolation of user-supplied values.
Callers receive plain Python dicts or typed dataclasses; they never construct
SQL themselves.

Responsibilities by section:
  - Schema introspection  (verify databases and tables exist)
  - Forecast results      (ml_serving.workforce_forecast_result)
  - PDF document registry (rag_meta.pdf_document_registry)
  - Chunk registry        (rag_meta.pdf_chunk_registry)
  - Vector index status   (rag_meta.vector_index_status)
  - Tool call audit       (rag_meta.tool_call_audit)
"""

from __future__ import annotations

import time
from datetime import date, datetime
from typing import Any

from src.common.logging import get_logger
from src.common.request_id import generate as new_uuid
from src.impala.client import ImpalaClientError, execute_many, execute_query, execute_write

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Schema introspection
# ---------------------------------------------------------------------------

def list_databases() -> list[str]:
    """Return all database names visible to the current Impala user."""
    rows = execute_query("SHOW DATABASES")
    # impyla returns column names that vary by cluster version: 'name' or 'Database'
    key = "name" if rows and "name" in rows[0] else list(rows[0].keys())[0] if rows else "name"
    return [r.get(key, r.get("Database", "")) for r in rows]


def list_tables(database: str) -> list[str]:
    """Return all table names in the given database."""
    rows = execute_query(f"SHOW TABLES IN {database}")
    key = "name" if rows and "name" in rows[0] else list(rows[0].keys())[0] if rows else "name"
    return [r.get(key, r.get("tab_name", "")) for r in rows]


def database_exists(database: str) -> bool:
    return database in list_databases()


def table_exists(database: str, table: str) -> bool:
    if not database_exists(database):
        return False
    return table in list_tables(database)


def verify_all_schemas() -> dict[str, bool]:
    """
    Check that every database and table required by the PoC exists.

    Returns a dict mapping "db.table" (or "db" for databases) to True/False.
    All values must be True before any job or tool runs.
    """
    required: dict[str, tuple[str, str | None]] = {
        "ml_raw":                            ("ml_raw",      None),
        "ml_raw.operational_timeseries":     ("ml_raw",      "operational_timeseries"),
        "ml_curated":                        ("ml_curated",  None),
        "ml_curated.workforce_daily_agg":    ("ml_curated",  "workforce_daily_agg"),
        "ml_feature":                        ("ml_feature",  None),
        "ml_feature.workforce_feature_store":("ml_feature",  "workforce_feature_store"),
        "ml_serving":                        ("ml_serving",  None),
        "ml_serving.workforce_forecast_result": ("ml_serving", "workforce_forecast_result"),
        "rag_meta":                          ("rag_meta",    None),
        "rag_meta.pdf_document_registry":    ("rag_meta",    "pdf_document_registry"),
        "rag_meta.pdf_chunk_registry":       ("rag_meta",    "pdf_chunk_registry"),
        "rag_meta.vector_index_status":      ("rag_meta",    "vector_index_status"),
        "rag_meta.tool_call_audit":          ("rag_meta",    "tool_call_audit"),
    }
    results: dict[str, bool] = {}
    for label, (db, tbl) in required.items():
        if tbl is None:
            results[label] = database_exists(db)
        else:
            results[label] = table_exists(db, tbl)
    return results


# ---------------------------------------------------------------------------
# Forecast results  (ml_serving.workforce_forecast_result)
# ---------------------------------------------------------------------------

def get_forecast_by_unit_and_period(
    unit_id: str,
    start_date: date,
    end_date: date,
) -> list[dict[str, Any]]:
    """
    Return forecast rows for a unit over a date range, ordered by forecast_date.

    Used by Forecast Tool (SK-TS2) as the Impala cache lookup before calling
    the ML endpoint (rules.md R14).
    """
    sql = """
        SELECT
            forecast_id,
            unit_id,
            forecast_date,
            forecast_horizon,
            predicted_active_workforce,
            lower_bound,
            upper_bound,
            model_version,
            generated_at
        FROM ml_serving.workforce_forecast_result
        WHERE unit_id = %s
          AND forecast_date >= %s
          AND forecast_date <= %s
        ORDER BY forecast_date ASC
    """
    return execute_query(sql, (unit_id, str(start_date), str(end_date)))


def get_latest_forecast_by_unit(unit_id: str, limit: int = 7) -> list[dict[str, Any]]:
    """Return the most recently generated forecast rows for a unit."""
    sql = """
        SELECT
            forecast_id,
            unit_id,
            forecast_date,
            forecast_horizon,
            predicted_active_workforce,
            lower_bound,
            upper_bound,
            model_version,
            generated_at
        FROM ml_serving.workforce_forecast_result
        WHERE unit_id = %s
        ORDER BY generated_at DESC, forecast_date ASC
        LIMIT %s
    """
    return execute_query(sql, (unit_id, limit))


def insert_forecast_rows(rows: list[dict[str, Any]]) -> int:
    """
    Batch-insert forecast result rows into ml_serving.workforce_forecast_result.

    Used by the Scoring and Publishing Job (SK-ML5).
    Each dict must have keys: unit_id, forecast_date, forecast_horizon,
    predicted_active_workforce, lower_bound, upper_bound, model_version.
    forecast_id and generated_at are assigned here.
    """
    sql = """
        INSERT INTO ml_serving.workforce_forecast_result
            (forecast_id, unit_id, forecast_date, forecast_horizon,
             predicted_active_workforce, lower_bound, upper_bound,
             model_version, generated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
    """
    params = [
        (
            new_uuid(),
            r["unit_id"],
            str(r["forecast_date"]),
            int(r["forecast_horizon"]),
            float(r["predicted_active_workforce"]),
            float(r["lower_bound"]) if r.get("lower_bound") is not None else None,
            float(r["upper_bound"]) if r.get("upper_bound") is not None else None,
            r["model_version"],
        )
        for r in rows
    ]
    return execute_many(sql, params)


# ---------------------------------------------------------------------------
# PDF document registry  (rag_meta.pdf_document_registry)
# ---------------------------------------------------------------------------

def get_new_documents() -> list[dict[str, Any]]:
    """
    Return all PDF documents with status = 'NEW'.

    Called by the PDF Polling Job to find unprocessed documents (rules.md R7).
    """
    sql = """
        SELECT document_id, document_name, document_version, source_path, category, uploaded_at
        FROM rag_meta.pdf_document_registry
        WHERE status = 'NEW'
        ORDER BY uploaded_at ASC
    """
    return execute_query(sql)


def register_document(
    document_name: str,
    source_path: str,
    category: str,
    document_version: str = "v1",
) -> str:
    """
    Register a new PDF document in the registry with status = 'NEW'.

    Returns the generated document_id. Used by admin/operator scripts to
    introduce a new PDF into the indexing pipeline.
    """
    document_id = new_uuid()
    sql = """
        INSERT INTO rag_meta.pdf_document_registry
            (document_id, document_name, document_version, source_path,
             category, uploaded_at, status, error_message)
        VALUES (%s, %s, %s, %s, %s, now(), 'NEW', NULL)
    """
    execute_write(sql, (document_id, document_name, document_version, source_path, category))
    logger.info("Registered document document_id=%s name=%s", document_id, document_name)
    return document_id


def set_document_status(
    document_id: str,
    status: str,
    error_message: str | None = None,
) -> None:
    """
    Update the processing status of a document.

    Valid transitions (rules.md R17):
        NEW -> PROCESSING  (by polling job)
        PROCESSING -> INDEXED  (by vector upsert job)
        PROCESSING -> ERROR    (by any pipeline job on failure)
    """
    valid = {"NEW", "PROCESSING", "INDEXED", "ERROR"}
    if status not in valid:
        raise ValueError(f"Invalid document status '{status}'. Must be one of {valid}.")

    sql = """
        UPDATE rag_meta.pdf_document_registry
        SET status = %s, error_message = %s
        WHERE document_id = %s
    """
    execute_write(sql, (status, error_message, document_id))
    logger.debug("Document status document_id=%s -> %s", document_id, status)


def get_document_by_id(document_id: str) -> dict[str, Any] | None:
    """Return a single document registry row, or None if not found."""
    rows = execute_query(
        "SELECT * FROM rag_meta.pdf_document_registry WHERE document_id = %s",
        (document_id,),
    )
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# Chunk registry  (rag_meta.pdf_chunk_registry)
# ---------------------------------------------------------------------------

def insert_chunks(chunks: list[dict[str, Any]]) -> int:
    """
    Batch-insert chunk rows into rag_meta.pdf_chunk_registry.

    Used by Chunking Job (SK-RAG4). Each dict must have:
        document_id, document_version, page_number, section_name, chunk_text.
    chunk_id and created_at are assigned here; embedding_status defaults to PENDING.
    """
    sql = """
        INSERT INTO rag_meta.pdf_chunk_registry
            (chunk_id, document_id, document_version, page_number,
             section_name, chunk_text, vector_id, embedding_status, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, NULL, 'PENDING', now())
    """
    params = [
        (
            new_uuid(),
            c["document_id"],
            c["document_version"],
            int(c["page_number"]),
            c.get("section_name"),
            c["chunk_text"],
        )
        for c in chunks
    ]
    return execute_many(sql, params)


def get_pending_chunks(document_id: str) -> list[dict[str, Any]]:
    """Return chunks for a document that have not yet been embedded."""
    sql = """
        SELECT chunk_id, document_id, document_version, page_number,
               section_name, chunk_text
        FROM rag_meta.pdf_chunk_registry
        WHERE document_id = %s
          AND embedding_status = 'PENDING'
        ORDER BY page_number ASC
    """
    return execute_query(sql, (document_id,))


def set_chunk_embedding_status(
    chunk_id: str,
    status: str,
    vector_id: str | None = None,
) -> None:
    """Update embedding_status and optionally set the Qdrant vector_id."""
    valid = {"PENDING", "EMBEDDED", "ERROR"}
    if status not in valid:
        raise ValueError(f"Invalid embedding_status '{status}'. Must be one of {valid}.")

    sql = """
        UPDATE rag_meta.pdf_chunk_registry
        SET embedding_status = %s, vector_id = %s
        WHERE chunk_id = %s
    """
    execute_write(sql, (status, vector_id, chunk_id))


def get_chunks_by_ids(chunk_ids: list[str]) -> list[dict[str, Any]]:
    """
    Retrieve chunk metadata rows by a list of chunk_ids.

    Used by RAG Tool (SK-TS3) to enrich Qdrant search results with document
    citation data (document_name, page_number, section_name).
    """
    if not chunk_ids:
        return []
    placeholders = ", ".join(["%s"] * len(chunk_ids))
    sql = f"""
        SELECT
            cr.chunk_id,
            cr.document_id,
            cr.document_version,
            cr.page_number,
            cr.section_name,
            cr.chunk_text,
            dr.document_name,
            dr.category
        FROM rag_meta.pdf_chunk_registry cr
        JOIN rag_meta.pdf_document_registry dr
          ON cr.document_id = dr.document_id
        WHERE cr.chunk_id IN ({placeholders})
    """
    return execute_query(sql, tuple(chunk_ids))


# ---------------------------------------------------------------------------
# Vector index status  (rag_meta.vector_index_status)
# ---------------------------------------------------------------------------

def insert_vector_index_status(
    document_id: str,
    document_version: str,
    qdrant_collection: str,
    indexed_chunk_count: int,
    status: str,
    error_message: str | None = None,
) -> None:
    """
    Write one indexing audit row after a Vector Upsert Job completes.

    Called after every batch Qdrant upsert (rules.md R18).
    """
    sql = """
        INSERT INTO rag_meta.vector_index_status
            (index_id, document_id, document_version, qdrant_collection,
             indexed_chunk_count, status, indexed_at, error_message)
        VALUES (%s, %s, %s, %s, %s, %s, now(), %s)
    """
    execute_write(
        sql,
        (
            new_uuid(),
            document_id,
            document_version,
            qdrant_collection,
            indexed_chunk_count,
            status,
            error_message,
        ),
    )


# ---------------------------------------------------------------------------
# RAG index summary  (read-only diagnostics used by RAG Tool and health checks)
# ---------------------------------------------------------------------------

def get_rag_index_summary() -> dict[str, int]:
    """
    Return document and chunk counts by status.

    Used by the RAG Tool to distinguish "Qdrant returned nothing" from
    "no documents have ever been indexed" — two different root causes that
    warrant different user-facing messages.

    Returns a dict with keys:
        total_documents   — all rows in pdf_document_registry
        indexed_documents — rows with status = 'INDEXED'
        total_chunks      — all rows in pdf_chunk_registry
        embedded_chunks   — rows with embedding_status = 'EMBEDDED'
    """
    doc_sql = """
        SELECT
            COUNT(*) AS total_documents,
            SUM(CASE WHEN status = 'INDEXED' THEN 1 ELSE 0 END) AS indexed_documents
        FROM rag_meta.pdf_document_registry
    """
    chunk_sql = """
        SELECT
            COUNT(*) AS total_chunks,
            SUM(CASE WHEN embedding_status = 'EMBEDDED' THEN 1 ELSE 0 END) AS embedded_chunks
        FROM rag_meta.pdf_chunk_registry
    """
    doc_rows = execute_query(doc_sql)
    chunk_rows = execute_query(chunk_sql)

    d = doc_rows[0] if doc_rows else {}
    c = chunk_rows[0] if chunk_rows else {}

    return {
        "total_documents":   int(d.get("total_documents") or 0),
        "indexed_documents": int(d.get("indexed_documents") or 0),
        "total_chunks":      int(c.get("total_chunks") or 0),
        "embedded_chunks":   int(c.get("embedded_chunks") or 0),
    }


# ---------------------------------------------------------------------------
# Tool call audit  (rag_meta.tool_call_audit)
# ---------------------------------------------------------------------------

def insert_tool_call_audit(
    request_id: str,
    user_id: str,
    tool_name: str,
    question: str,
    status: str,
    response_time_ms: int,
) -> None:
    """
    Write one audit row for a completed tool call (rules.md R16).

    Called by every tool handler in the Tool Server immediately after the
    tool function returns, regardless of success or failure.

    question is truncated to 2000 characters to stay within Impala STRING limits
    when the user input is unusually long.
    """
    MAX_QUESTION_LEN = 2000
    sql = """
        INSERT INTO rag_meta.tool_call_audit
            (request_id, user_id, tool_name, question, status, response_time_ms, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, now())
    """
    execute_write(
        sql,
        (
            request_id,
            user_id or "anonymous",
            tool_name,
            question[:MAX_QUESTION_LEN],
            status,
            response_time_ms,
        ),
    )
