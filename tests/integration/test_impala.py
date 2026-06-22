"""
Impala integration tests — schema, DML, dan tool-level queries.

Semua test di sini membutuhkan koneksi Impala live via env vars.
Dilewati otomatis jika IMPALA_HOST tidak di-set.

Run:
    # Dari CAI Session atau lokal dengan .env yang sudah dikonfigurasi:
    python -m pytest tests/integration/test_impala.py -v

    # Satu test saja:
    python -m pytest tests/integration/test_impala.py::test_write_and_read_audit -v

    # Standalone (tanpa pytest):
    python tests/integration/test_impala.py
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

# --- project root on sys.path ---
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pytest

IMPALA_HOST = os.getenv("IMPALA_HOST", "")
pytestmark = pytest.mark.skipif(
    not IMPALA_HOST,
    reason="IMPALA_HOST not set — skipping Impala integration tests",
)


# =============================================================================
# 1. Connectivity
# =============================================================================

def test_settings_valid():
    """Settings loader resolves all required fields without error."""
    from src.config.settings import get_settings
    s = get_settings()
    assert s.impala_host
    assert s.impala_port > 0
    assert s.impala_auth_mode in ("ldap", "kerberos", "plain")
    assert s.qdrant_vector_dim > 0


def test_impala_ping():
    """Impala responds to SELECT 1 — basic connectivity check."""
    from src.impala.client import execute_query
    rows = execute_query("SELECT 1 AS ping")
    assert rows, "SELECT 1 returned no rows"
    assert rows[0].get("ping") == 1


def test_impala_version():
    """Impala version string is accessible — confirms DBAPI response format."""
    from src.impala.client import execute_query
    rows = execute_query("SELECT version() AS ver")
    assert rows
    assert rows[0].get("ver"), "version() returned empty string"


# =============================================================================
# 2. Schema existence
# =============================================================================

def test_ml_databases_exist():
    """All ML databases created by 001_create_ml_schema.sql must exist."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW DATABASES")
    names = {r.get("name", r.get("Database", "")) for r in rows}
    for db in ("ml_raw", "ml_curated", "ml_feature", "ml_serving"):
        assert db in names, (
            f"Database '{db}' missing — run: python scripts/init_impala_schema.py"
        )


def test_rag_database_exists():
    """rag_meta database created by 002_create_rag_schema.sql must exist."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW DATABASES")
    names = {r.get("name", r.get("Database", "")) for r in rows}
    assert "rag_meta" in names, (
        "Database 'rag_meta' missing — run: python scripts/init_impala_schema.py"
    )


def test_ml_tables_exist():
    """All ML tables must exist in their respective databases."""
    from src.impala.client import execute_query
    expected = {
        "ml_raw": ["operational_timeseries"],
        "ml_curated": ["workforce_daily_agg"],
        "ml_feature": ["workforce_feature_store"],
        "ml_serving": ["workforce_forecast_result"],
    }
    for db, tables in expected.items():
        rows = execute_query(f"SHOW TABLES IN {db}")
        names = {r.get("name", r.get("tab_name", "")) for r in rows}
        for table in tables:
            assert table in names, f"Table '{db}.{table}' missing"


def test_rag_tables_exist():
    """All four RAG metadata tables must exist in rag_meta."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW TABLES IN rag_meta")
    names = {r.get("name", r.get("tab_name", "")) for r in rows}
    for table in (
        "pdf_document_registry",
        "pdf_chunk_registry",
        "vector_index_status",
        "tool_call_audit",
    ):
        assert table in names, f"Table 'rag_meta.{table}' missing"


def test_table_columns_ml_raw():
    """ml_raw.operational_timeseries must have the expected columns."""
    from src.impala.client import execute_query
    rows = execute_query("DESCRIBE ml_raw.operational_timeseries")
    col_names = {r.get("name", r.get("#  name", "")).lower() for r in rows}
    for col in ("record_id", "unit_id", "activity_date", "active_workforce", "ingested_at"):
        assert col in col_names, f"Column '{col}' missing from ml_raw.operational_timeseries"


def test_table_columns_forecast_result():
    """ml_serving.workforce_forecast_result must match the BRD schema."""
    from src.impala.client import execute_query
    rows = execute_query("DESCRIBE ml_serving.workforce_forecast_result")
    col_names = {r.get("name", r.get("#  name", "")).lower() for r in rows}
    for col in (
        "forecast_id", "unit_id", "forecast_date", "forecast_horizon",
        "predicted_active_workforce", "lower_bound", "upper_bound",
        "model_version", "generated_at",
    ):
        assert col in col_names, f"Column '{col}' missing from ml_serving.workforce_forecast_result"


# =============================================================================
# 3. DML round-trip — tool_call_audit (safe: self-contained test row)
# =============================================================================

def test_write_and_read_audit():
    """
    INSERT a test audit row then SELECT it back.
    Validates end-to-end DML: write path, read path, and timestamp handling.
    Cleans up the test row after verification.
    """
    from src.impala.client import execute_query, execute_write
    from src.impala.repository import insert_tool_call_audit

    request_id = f"test-{uuid.uuid4()}"
    insert_tool_call_audit(
        request_id=request_id,
        user_id="pytest",
        tool_name="test_write_and_read_audit",
        question="integration test question",
        status="SUCCESS",
        response_time_ms=42,
    )

    rows = execute_query(
        "SELECT request_id, user_id, tool_name, status, response_time_ms "
        "FROM rag_meta.tool_call_audit "
        "WHERE request_id = %s",
        parameters=(request_id,),
    )
    assert rows, f"Audit row with request_id={request_id} not found after INSERT"
    row = rows[0]
    assert row["user_id"] == "pytest"
    assert row["status"] == "SUCCESS"
    assert row["response_time_ms"] == 42

    # Clean up
    execute_write(
        "DELETE FROM rag_meta.tool_call_audit WHERE request_id = %s",
        parameters=(request_id,),
    )


def test_write_and_read_raw_timeseries():
    """
    INSERT a synthetic timeseries row into ml_raw.operational_timeseries and read it back.
    Verifies the CSV load path is functional end-to-end.
    Cleans up after.
    """
    from src.impala.client import execute_query, execute_write

    record_id = str(uuid.uuid4())
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    test_date = (date.today() - timedelta(days=1)).isoformat()

    sql_insert = """
        INSERT INTO ml_raw.operational_timeseries
            (record_id, unit_id, activity_date, active_workforce,
             activity_count, region, source_system, ingested_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """
    execute_write(sql_insert, (
        record_id, "TEST-UNIT", test_date, 123.0, 456.0, "test-region", "pytest", now,
    ))

    rows = execute_query(
        "SELECT unit_id, active_workforce, source_system "
        "FROM ml_raw.operational_timeseries WHERE record_id = %s",
        parameters=(record_id,),
    )
    assert rows, f"Timeseries row record_id={record_id} not found after INSERT"
    assert rows[0]["unit_id"] == "TEST-UNIT"
    assert rows[0]["active_workforce"] == 123.0
    assert rows[0]["source_system"] == "pytest"

    execute_write(
        "DELETE FROM ml_raw.operational_timeseries WHERE record_id = %s",
        parameters=(record_id,),
    )


# =============================================================================
# 4. Repository layer
# =============================================================================

def test_repository_get_new_documents():
    """get_new_documents() must return a list (empty is fine — schema must work)."""
    from src.impala.repository import get_new_documents
    docs = get_new_documents()
    assert isinstance(docs, list)


def test_repository_forecast_query_empty():
    """
    Forecast query on a non-existent unit must return empty list, not raise.
    Validates that the repository handles zero-row results correctly.
    """
    from src.impala.repository import get_forecast_results
    results = get_forecast_results(
        unit_id="UNIT-PYTEST-NONEXISTENT",
        start_date=date.today(),
        end_date=date.today() + timedelta(days=7),
    )
    assert isinstance(results, list)
    assert len(results) == 0


def test_repository_verify_all_schemas():
    """verify_all_schemas() must return True for every required object."""
    from src.impala.repository import verify_all_schemas
    result = verify_all_schemas()
    failures = [k for k, v in result.items() if not v]
    assert not failures, f"Missing schema objects: {failures}"


# =============================================================================
# Standalone runner (no pytest needed)
# =============================================================================

if __name__ == "__main__":
    if not IMPALA_HOST:
        print("IMPALA_HOST not set. Set env vars from .env.example and retry.")
        sys.exit(1)

    tests = [
        test_settings_valid,
        test_impala_ping,
        test_impala_version,
        test_ml_databases_exist,
        test_rag_database_exists,
        test_ml_tables_exist,
        test_rag_tables_exist,
        test_table_columns_ml_raw,
        test_table_columns_forecast_result,
        test_write_and_read_audit,
        test_write_and_read_raw_timeseries,
        test_repository_get_new_documents,
        test_repository_forecast_query_empty,
        test_repository_verify_all_schemas,
    ]

    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  [PASS] {fn.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  [FAIL] {fn.__name__}: {exc}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
