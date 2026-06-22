"""
Phase 1 connectivity smoke tests.

These tests require a live Impala connection configured via environment variables.
They are NOT unit tests — they validate real infrastructure.

Run from a CAI Session or locally with a configured .env:
    python -m pytest tests/integration/test_phase1_connectivity.py -v

Skipped automatically if IMPALA_HOST is not set.
"""

import os
import pytest

IMPALA_HOST = os.getenv("IMPALA_HOST", "")

pytestmark = pytest.mark.skipif(
    not IMPALA_HOST,
    reason="IMPALA_HOST not set — skipping integration tests (set env vars from .env.example)",
)


def test_settings_load():
    """Settings must load without raising on a configured environment."""
    from src.config.settings import get_settings
    s = get_settings()
    assert s.impala_host, "IMPALA_HOST must not be empty"
    assert s.impala_port > 0
    assert s.impala_auth_mode in ("ldap", "kerberos", "plain")


def test_impala_health_check():
    """Impala must be reachable and respond to SELECT 1."""
    from src.impala.client import health_check
    result = health_check()
    assert result is True


def test_ml_schemas_exist():
    """All ML Impala databases created by 001_create_ml_schema.sql must exist."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW DATABASES")
    db_names = {r.get("name", "") for r in rows}
    for db in ("ml_raw", "ml_curated", "ml_feature", "ml_serving"):
        assert db in db_names, f"Database '{db}' not found in Impala — run sql/001_create_ml_schema.sql"


def test_rag_schemas_exist():
    """RAG metadata database created by 002_create_rag_schema.sql must exist."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW DATABASES")
    db_names = {r.get("name", "") for r in rows}
    assert "rag_meta" in db_names, "Database 'rag_meta' not found — run sql/002_create_rag_schema.sql"


def test_ml_tables_exist():
    """Core ML serving table must exist after DDL execution."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW TABLES IN ml_serving")
    table_names = {r.get("name", "") for r in rows}
    assert "workforce_forecast_result" in table_names


def test_rag_tables_exist():
    """All four RAG metadata tables must exist after DDL execution."""
    from src.impala.client import execute_query
    rows = execute_query("SHOW TABLES IN rag_meta")
    table_names = {r.get("name", "") for r in rows}
    for table in ("pdf_document_registry", "pdf_chunk_registry", "vector_index_status", "tool_call_audit"):
        assert table in table_names, f"Table 'rag_meta.{table}' not found — run sql/002_create_rag_schema.sql"


def test_request_id_generation():
    """Request ID must be a non-empty UUID string."""
    from src.common.request_id import generate, generate_prefixed
    rid = generate()
    assert len(rid) == 36
    assert rid.count("-") == 4

    prefixed = generate_prefixed("forecast")
    assert prefixed.startswith("forecast-")
    assert len(prefixed) > len("forecast-")
