#!/usr/bin/env python3
"""
Initialise Impala schema for the Cloudera AI Workbench PoC.

Executes sql/001_create_ml_schema.sql then sql/002_create_rag_schema.sql
against the Impala cluster configured in environment variables.

All CREATE statements use IF NOT EXISTS — safe to re-run at any time.

Usage
-----
From the project root:

    python scripts/init_impala_schema.py

Options:
    --dry-run           Parse and log statements without executing them.
    --stop-on-error     Abort immediately if any statement fails (default: continue).
    --files 001 002     Run only the specified file numbers (space-separated).
    --verify-only       Skip DDL execution; only verify that schemas already exist.

Environment variables (see .env.example):
    IMPALA_HOST, IMPALA_PORT, IMPALA_USER, IMPALA_PASSWORD, IMPALA_AUTH_MODE
"""

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap: allow running as  python scripts/init_impala_schema.py
# from the project root without installing the package.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.logging import get_logger
from src.config.settings import get_settings
from src.impala.client import ImpalaClientError, health_check
from src.impala.ddl_runner import DDLRunResult, SQL_FILES_ORDERED, run_all_schema_files, summarise
from src.impala.repository import verify_all_schemas

logger = get_logger("init_impala_schema")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialise Impala schema for the Cloudera AI Workbench PoC."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and log SQL statements without executing them against Impala.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately if any DDL statement fails. Default: continue and report all failures.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        metavar="PREFIX",
        help=(
            "Run only specific SQL files by numeric prefix. "
            "E.g. --files 001 002   runs only 001_create_ml_schema.sql and 002_create_rag_schema.sql."
        ),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip DDL execution and only check that all required schemas already exist.",
    )
    return parser.parse_args()


def _resolve_files(prefixes: list[str] | None) -> list[str]:
    """Map numeric prefixes like ['001'] to full filenames from SQL_FILES_ORDERED."""
    if not prefixes:
        return SQL_FILES_ORDERED
    selected = []
    for prefix in prefixes:
        matches = [f for f in SQL_FILES_ORDERED if f.startswith(prefix)]
        if not matches:
            logger.error("No SQL file found with prefix '%s'. Available: %s", prefix, SQL_FILES_ORDERED)
            sys.exit(1)
        selected.extend(matches)
    return selected


def _print_connection_info() -> None:
    s = get_settings()
    logger.info("Impala connection: host=%s port=%d database=%s auth=%s",
                s.impala_host, s.impala_port, s.impala_database, s.impala_auth_mode)


def _run_verify() -> int:
    """Verify all schemas exist and print a report. Returns exit code."""
    logger.info("Verifying Impala schema existence...")
    results = verify_all_schemas()

    all_ok = True
    missing = []
    for label, exists in results.items():
        state = "OK     " if exists else "MISSING"
        logger.info("  %s  %s", state, label)
        if not exists:
            all_ok = False
            missing.append(label)

    if all_ok:
        logger.info("All schemas and tables verified successfully.")
        return 0
    else:
        logger.error(
            "%d object(s) missing: %s",
            len(missing), ", ".join(missing),
        )
        logger.error(
            "Run without --verify-only to create them: "
            "python scripts/init_impala_schema.py"
        )
        return 1


def main() -> int:
    args = _parse_args()
    sql_dir = PROJECT_ROOT / "sql"

    logger.info("=" * 60)
    logger.info("Cloudera AI Workbench PoC — Impala Schema Init")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Settings validation (will raise with a clear message if env vars missing)
    # ------------------------------------------------------------------
    try:
        _print_connection_info()
    except Exception as exc:
        logger.error("Configuration error: %s", exc)
        logger.error("Check your .env file or CAI environment variables (see .env.example).")
        return 2

    # ------------------------------------------------------------------
    # Connectivity check (skip for dry-run — no connection needed)
    # ------------------------------------------------------------------
    if not args.dry_run and not args.verify_only:
        logger.info("Testing Impala connectivity...")
        try:
            health_check()
            logger.info("Impala connection OK.")
        except ImpalaClientError as exc:
            logger.error("Cannot connect to Impala: %s", exc)
            logger.error(
                "Check IMPALA_HOST, IMPALA_PORT, IMPALA_USER, IMPALA_PASSWORD, IMPALA_AUTH_MODE."
            )
            return 1
        except NotImplementedError as exc:
            logger.error("impyla not installed: %s", exc)
            logger.error("Run: pip install impyla thrift thrift-sasl")
            return 1

    # ------------------------------------------------------------------
    # Verify-only mode
    # ------------------------------------------------------------------
    if args.verify_only:
        try:
            return _run_verify()
        except ImpalaClientError as exc:
            logger.error("Impala error during verification: %s", exc)
            return 1

    # ------------------------------------------------------------------
    # DDL execution
    # ------------------------------------------------------------------
    files = _resolve_files(args.files)

    if args.dry_run:
        logger.info("DRY-RUN mode — no statements will be executed.")

    results: list[DDLRunResult] = run_all_schema_files(
        sql_dir,
        dry_run=args.dry_run,
        stop_on_error=args.stop_on_error,
        files=files,
    )

    summarise(results)

    total_failed = sum(r.failed for r in results)
    if total_failed > 0:
        logger.error(
            "%d statement(s) failed. Review errors above. "
            "All CREATE ... IF NOT EXISTS statements are idempotent — "
            "fix the failing statement and re-run.",
            total_failed,
        )
        return 1

    # ------------------------------------------------------------------
    # Post-run verification (skip for dry-run)
    # ------------------------------------------------------------------
    if not args.dry_run:
        logger.info("Running post-init schema verification...")
        exit_code = _run_verify()
        if exit_code != 0:
            logger.error(
                "Schema verification failed after DDL execution. "
                "Some objects may not have been created correctly."
            )
            return exit_code

    logger.info("Schema initialisation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
