"""
Impala connection and query utility.

This module is the only place in the codebase that opens Impala connections.
All jobs and tools import from here — never open impyla connections directly.

Connection parameters are read exclusively from environment variables via
src.config.settings (rules.md R9 — no hardcoded credentials).

TODO (CAI environment): Confirm the correct auth_mechanism value for your
Cloudera Data Platform cluster. Common values:
  - LDAP auth:      auth_mechanism="PLAIN", use_ssl=False (or True with TLS)
  - Kerberos auth:  auth_mechanism="GSSAPI", kerberos_service_name="impala"
  - No auth (dev):  auth_mechanism="NOSASL"

TODO (CAI environment): If your cluster uses TLS, set use_ssl=True and
provide ca_cert path via an additional env var if required.
"""

import contextlib
import time
from typing import Any, Generator

from src.common.logging import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)

# impyla is the DBAPI 2.0 driver for Impala.
# It is listed in requirements.txt. In CAI runtime it may be pre-installed.
try:
    from impala.dbapi import connect as impyla_connect
    from impala.error import Error as ImpylaError
    _IMPYLA_AVAILABLE = True
except ImportError:
    _IMPYLA_AVAILABLE = False
    logger.warning(
        "impyla not installed. Impala client will raise NotImplementedError. "
        "Run: pip install impyla thrift thrift-sasl"
    )


class ImpalaClientError(Exception):
    """Raised for connection or query errors in this module."""


def _build_connect_kwargs() -> dict[str, Any]:
    """Build impyla connect() kwargs from settings. All values from env vars."""
    s = get_settings()

    kwargs: dict[str, Any] = {
        "host": s.impala_host,
        "port": s.impala_port,
        "database": s.impala_database,
        "timeout": 120,
    }

    if s.impala_auth_mode == "ldap":
        kwargs["auth_mechanism"] = "PLAIN"
        kwargs["user"] = s.impala_user
        kwargs["password"] = s.impala_password

    elif s.impala_auth_mode == "kerberos":
        # TODO (CAI environment): Confirm kerberos_service_name with your cluster admin.
        kwargs["auth_mechanism"] = "GSSAPI"
        kwargs["kerberos_service_name"] = "impala"
        kwargs["use_ssl"] = True

    elif s.impala_auth_mode == "plain":
        kwargs["auth_mechanism"] = "NOSASL"
        kwargs["user"] = s.impala_user

    return kwargs


@contextlib.contextmanager
def get_connection() -> Generator[Any, None, None]:
    """
    Context manager that yields an open Impala DBAPI connection.

    Usage:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")

    The connection is closed automatically on exit, even on error.
    """
    if not _IMPYLA_AVAILABLE:
        raise NotImplementedError(
            "impyla is not installed. Cannot open Impala connection. "
            "Install requirements: pip install impyla thrift thrift-sasl"
        )

    kwargs = _build_connect_kwargs()
    s = get_settings()

    logger.debug(
        "Opening Impala connection host=%s port=%d database=%s auth=%s",
        s.impala_host, s.impala_port, s.impala_database, s.impala_auth_mode,
    )

    conn = None
    try:
        conn = impyla_connect(**kwargs)
        yield conn
    except ImpylaError as exc:
        raise ImpalaClientError(f"Impala connection error: {exc}") from exc
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def execute_query(sql: str, parameters: tuple | None = None) -> list[dict[str, Any]]:
    """
    Execute a SELECT query and return rows as a list of dicts.

    Parameters are passed as a tuple for parameterised queries (prevents SQL injection).
    Example:
        rows = execute_query(
            "SELECT * FROM ml_serving.workforce_forecast_result WHERE unit_id = %s",
            ("OPS001",)
        )

    Returns an empty list if the query returns no rows.
    """
    start = time.monotonic()
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            if parameters:
                cursor.execute(sql, parameters)
            else:
                cursor.execute(sql)

            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]

            elapsed = round(time.monotonic() - start, 3)
            logger.debug("execute_query rows=%d duration=%ss", len(rows), elapsed)
            return rows

        except Exception as exc:
            raise ImpalaClientError(f"Query failed: {exc}\nSQL: {sql}") from exc
        finally:
            cursor.close()


def execute_write(sql: str, parameters: tuple | None = None) -> int:
    """
    Execute an INSERT, UPDATE, or DDL statement.

    Returns the cursor rowcount (may be -1 for DDL on some Impala versions).
    Commits are not needed — Impala auto-commits DML.

    Example:
        execute_write(
            "INSERT INTO rag_meta.tool_call_audit VALUES (%s, %s, %s, %s, %s, %s, now())",
            (request_id, user_id, tool_name, question, status, response_ms)
        )
    """
    start = time.monotonic()
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            if parameters:
                cursor.execute(sql, parameters)
            else:
                cursor.execute(sql)

            rowcount = cursor.rowcount
            elapsed = round(time.monotonic() - start, 3)
            logger.debug("execute_write rowcount=%s duration=%ss", rowcount, elapsed)
            return rowcount

        except Exception as exc:
            raise ImpalaClientError(f"Write failed: {exc}\nSQL: {sql}") from exc
        finally:
            cursor.close()


def execute_many(sql: str, parameter_list: list[tuple]) -> int:
    """
    Execute a parameterised write statement for multiple rows in one cursor session.

    Use this for batch inserts (e.g., inserting all chunk rows in one job step).
    Returns total rows affected.
    """
    if not parameter_list:
        return 0

    start = time.monotonic()
    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.executemany(sql, parameter_list)
            rowcount = len(parameter_list)
            elapsed = round(time.monotonic() - start, 3)
            logger.debug("execute_many rows=%d duration=%ss", rowcount, elapsed)
            return rowcount

        except Exception as exc:
            raise ImpalaClientError(f"Batch write failed: {exc}\nSQL: {sql}") from exc
        finally:
            cursor.close()


def health_check() -> bool:
    """
    Verify that Impala is reachable and the configured database exists.
    Returns True on success, raises ImpalaClientError on failure.

    Use this in job scripts at startup and in tool server health endpoints.
    """
    try:
        rows = execute_query("SELECT 1 AS ping")
        return rows[0]["ping"] == 1
    except Exception as exc:
        raise ImpalaClientError(f"Impala health check failed: {exc}") from exc
