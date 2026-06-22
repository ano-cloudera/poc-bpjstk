#!/usr/bin/env python3
"""
Impala connection and schema validation script.

Runs a progressive series of checks and prints a clear PASS / FAIL result
for each one. Designed to be run from a CAI Session or local terminal to
confirm the Impala foundation is healthy before Phase 2 begins.

Usage
-----
From the project root:

    python scripts/test_impala_connection.py

Options:
    --verbose   Show full row content for data-presence checks.
    --check     Run only the specified check name(s) (space-separated).
                Available check names are printed with --list.
    --list      List all available check names and exit.

Exit codes:
    0   All checks passed.
    1   One or more checks failed.
    2   Configuration or import error (no Impala connection attempted).

Environment variables (see .env.example):
    IMPALA_HOST, IMPALA_PORT, IMPALA_USER, IMPALA_PASSWORD, IMPALA_AUTH_MODE
"""

import argparse
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.logging import get_logger
from src.config.settings import get_settings
from src.impala.client import ImpalaClientError, execute_query, health_check
from src.impala.repository import verify_all_schemas

logger = get_logger("test_impala_connection")

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class CheckResult:
    name: str
    description: str
    status: str        # PASS | FAIL | SKIP
    detail: str = ""
    duration_ms: int = 0


class ImpalaTestSuite:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._results: list[CheckResult] = []
        self._connection_ok = False  # gate flag: skip data checks if connection fails

    # ------------------------------------------------------------------
    # Check registration
    # ------------------------------------------------------------------

    def _check(self, name: str, description: str) -> Callable:
        """Decorator that registers a check function with the suite."""
        def decorator(fn: Callable) -> Callable:
            def wrapped():
                start = time.monotonic()
                try:
                    status, detail = fn()
                except Exception as exc:
                    status = FAIL
                    detail = f"{type(exc).__name__}: {exc}"
                    if self.verbose:
                        detail += "\n" + traceback.format_exc()
                elapsed_ms = int((time.monotonic() - start) * 1000)
                result = CheckResult(name, description, status, detail, elapsed_ms)
                self._results.append(result)
                _print_result(result)
                return result
            wrapped._check_name = name
            return wrapped
        return decorator

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def check_settings(self) -> CheckResult:
        start = time.monotonic()
        try:
            s = get_settings()
            if not s.impala_host:
                status, detail = FAIL, "IMPALA_HOST is empty — set it in .env or CAI env vars."
            elif not s.impala_user:
                status, detail = FAIL, "IMPALA_USER is empty — set it in .env or CAI env vars."
            else:
                status = PASS
                detail = (
                    f"host={s.impala_host} port={s.impala_port} "
                    f"database={s.impala_database} auth={s.impala_auth_mode}"
                )
        except Exception as exc:
            status = FAIL
            detail = f"Settings failed to load: {exc}"
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("settings", "Load and validate settings from env vars", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_impyla_import(self) -> CheckResult:
        start = time.monotonic()
        try:
            import impala.dbapi  # noqa: F401
            status = PASS
            detail = "impyla imported successfully"
        except ImportError as exc:
            status = FAIL
            detail = f"impyla not installed: {exc}. Run: pip install impyla thrift thrift-sasl"
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("impyla_import", "Import impyla DBAPI driver", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_connection(self) -> CheckResult:
        start = time.monotonic()
        try:
            health_check()
            status = PASS
            detail = "SELECT 1 returned successfully"
            self._connection_ok = True
        except ImpalaClientError as exc:
            status = FAIL
            detail = str(exc)
        except NotImplementedError as exc:
            status = SKIP
            detail = str(exc)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("connection", "Open Impala connection and execute SELECT 1", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_databases(self) -> CheckResult:
        if not self._connection_ok:
            result = CheckResult("databases", "Verify all PoC databases exist", SKIP, "Skipped — connection check failed")
            self._results.append(result)
            _print_result(result)
            return result

        start = time.monotonic()
        try:
            results = verify_all_schemas()
            db_results = {k: v for k, v in results.items() if "." not in k}
            missing = [k for k, v in db_results.items() if not v]
            if missing:
                status = FAIL
                detail = f"Missing databases: {', '.join(missing)}. Run: python scripts/init_impala_schema.py"
            else:
                status = PASS
                detail = f"All {len(db_results)} databases exist: {', '.join(db_results)}"
        except Exception as exc:
            status = FAIL
            detail = str(exc)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("databases", "Verify all PoC databases exist", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_tables(self) -> CheckResult:
        if not self._connection_ok:
            result = CheckResult("tables", "Verify all PoC tables exist", SKIP, "Skipped — connection check failed")
            self._results.append(result)
            _print_result(result)
            return result

        start = time.monotonic()
        try:
            results = verify_all_schemas()
            tbl_results = {k: v for k, v in results.items() if "." in k}
            missing = [k for k, v in tbl_results.items() if not v]
            if missing:
                status = FAIL
                detail = (
                    f"{len(missing)} table(s) missing: {', '.join(missing)}. "
                    "Run: python scripts/init_impala_schema.py"
                )
            else:
                status = PASS
                detail = f"All {len(tbl_results)} tables exist."
        except Exception as exc:
            status = FAIL
            detail = str(exc)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("tables", "Verify all PoC tables exist", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_forecast_table_queryable(self) -> CheckResult:
        if not self._connection_ok:
            result = CheckResult("forecast_query", "Query ml_serving.workforce_forecast_result", SKIP, "Skipped")
            self._results.append(result)
            _print_result(result)
            return result

        start = time.monotonic()
        try:
            rows = execute_query(
                "SELECT COUNT(*) AS cnt FROM ml_serving.workforce_forecast_result"
            )
            count = rows[0].get("cnt", 0) if rows else 0
            status = PASS
            detail = f"Table queryable. Row count: {count} (0 is expected for a fresh schema)."
            if self.verbose and count > 0:
                sample = execute_query(
                    "SELECT * FROM ml_serving.workforce_forecast_result LIMIT 3"
                )
                detail += f"\nSample rows: {sample}"
        except Exception as exc:
            status = FAIL
            detail = str(exc)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("forecast_query", "Query ml_serving.workforce_forecast_result", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_rag_tables_queryable(self) -> CheckResult:
        if not self._connection_ok:
            result = CheckResult("rag_query", "Query all rag_meta tables", SKIP, "Skipped")
            self._results.append(result)
            _print_result(result)
            return result

        start = time.monotonic()
        tables = [
            "rag_meta.pdf_document_registry",
            "rag_meta.pdf_chunk_registry",
            "rag_meta.vector_index_status",
            "rag_meta.tool_call_audit",
        ]
        failed_tables = []
        counts: dict[str, int] = {}
        try:
            for tbl in tables:
                rows = execute_query(f"SELECT COUNT(*) AS cnt FROM {tbl}")
                counts[tbl] = rows[0].get("cnt", 0) if rows else 0
            status = PASS
            detail = "  |  ".join(f"{t.split('.')[1]}={c}" for t, c in counts.items())
        except Exception as exc:
            status = FAIL
            detail = str(exc)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("rag_query", "Query all rag_meta tables", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    def check_write_and_read(self) -> CheckResult:
        """Insert and read back a test audit row to verify DML works end-to-end."""
        if not self._connection_ok:
            result = CheckResult("write_read", "Insert and read a test audit row (DML round-trip)", SKIP, "Skipped")
            self._results.append(result)
            _print_result(result)
            return result

        start = time.monotonic()
        import uuid
        test_request_id = f"test-{uuid.uuid4().hex[:8]}"
        try:
            from src.impala.repository import insert_tool_call_audit
            insert_tool_call_audit(
                request_id=test_request_id,
                user_id="test_script",
                tool_name="connection_test",
                question="Impala write/read test from scripts/test_impala_connection.py",
                status="SUCCESS",
                response_time_ms=0,
            )
            rows = execute_query(
                "SELECT request_id FROM rag_meta.tool_call_audit WHERE request_id = %s",
                (test_request_id,),
            )
            if rows and rows[0].get("request_id") == test_request_id:
                status = PASS
                detail = f"Wrote and read back request_id={test_request_id} successfully."
            else:
                status = FAIL
                detail = (
                    f"Inserted request_id={test_request_id} but SELECT returned no matching row. "
                    "Impala may have a metadata cache delay — try --check write_read again."
                )
        except Exception as exc:
            status = FAIL
            detail = str(exc)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        result = CheckResult("write_read", "Insert and read a test audit row (DML round-trip)", status, detail, elapsed_ms)
        self._results.append(result)
        _print_result(result)
        return result

    # ------------------------------------------------------------------
    # Runner
    # ------------------------------------------------------------------

    def run_all(self, only: list[str] | None = None) -> list[CheckResult]:
        all_checks: list[Callable] = [
            self.check_settings,
            self.check_impyla_import,
            self.check_connection,
            self.check_databases,
            self.check_tables,
            self.check_forecast_table_queryable,
            self.check_rag_tables_queryable,
            self.check_write_and_read,
        ]
        for check_fn in all_checks:
            name = getattr(check_fn, "_check_name", check_fn.__name__.replace("check_", ""))
            if only and name not in only:
                continue
            check_fn()
        return self._results


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_result(r: CheckResult) -> None:
    icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "SKIP": "[SKIP]"}[r.status]
    logger.info("%s  %-35s %dms", icon, r.description, r.duration_ms)
    if r.detail:
        for line in r.detail.splitlines():
            logger.info("         %s", line)


def _print_summary(results: list[CheckResult]) -> None:
    passed = sum(1 for r in results if r.status == PASS)
    failed = sum(1 for r in results if r.status == FAIL)
    skipped = sum(1 for r in results if r.status == SKIP)
    logger.info("=" * 60)
    logger.info(
        "RESULT  %d passed  %d failed  %d skipped  (total %d)",
        passed, failed, skipped, len(results),
    )
    if failed:
        logger.error("Fix the failing checks above, then re-run.")
        logger.error(
            "If schemas are missing: python scripts/init_impala_schema.py"
        )
    else:
        logger.info("All checks passed. Impala foundation is healthy.")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test Impala connection and schema for the Cloudera AI Workbench PoC."
    )
    parser.add_argument("--verbose", action="store_true", help="Show row data for queryable checks.")
    parser.add_argument(
        "--check",
        nargs="+",
        metavar="NAME",
        help="Run only the specified check name(s). Use --list to see names.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available check names and exit.",
    )
    return parser.parse_args()


ALL_CHECK_NAMES = [
    "settings",
    "impyla_import",
    "connection",
    "databases",
    "tables",
    "forecast_query",
    "rag_query",
    "write_read",
]


def main() -> int:
    args = _parse_args()

    if args.list:
        print("Available checks:")
        for name in ALL_CHECK_NAMES:
            print(f"  {name}")
        return 0

    logger.info("=" * 60)
    logger.info("Cloudera AI Workbench PoC — Impala Connection Tests")
    logger.info("=" * 60)

    suite = ImpalaTestSuite(verbose=args.verbose)
    results = suite.run_all(only=args.check)
    _print_summary(results)

    failed = sum(1 for r in results if r.status == FAIL)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
