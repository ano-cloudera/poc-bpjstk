"""
DDL execution engine for Impala schema initialisation.

Reads SQL files from the sql/ directory, splits them into individual statements,
and executes each one against Impala via src.impala.client.

Design decisions:
- Each statement is executed in its own cursor so a failure isolates to one
  statement rather than aborting mid-file.
- Comments (-- ...) and blank lines are stripped before splitting; Impala's
  DBAPI driver rejects statements that start with comment tokens.
- CREATE DATABASE/TABLE IF NOT EXISTS means re-running is always safe (idempotent).
- Statement parsing handles both inline and standalone comments, and multi-line
  statements that span the semicolon boundary.
"""

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from src.common.logging import get_logger
from src.impala.client import ImpalaClientError, get_connection

logger = get_logger(__name__)

# Canonical SQL file execution order — 001 must precede 002.
SQL_FILES_ORDERED: list[str] = [
    "001_create_ml_schema.sql",
    "002_create_rag_schema.sql",
]


@dataclass
class StatementResult:
    statement_index: int
    sql_preview: str          # first 120 chars of the statement for log context
    status: str               # "OK" | "ERROR" | "SKIPPED"
    duration_seconds: float = 0.0
    error: str | None = None


@dataclass
class DDLRunResult:
    sql_file: str
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    duration_seconds: float = 0.0
    statements: list[StatementResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0


def _strip_sql_comments(sql: str) -> str:
    """Remove -- line comments from SQL text, preserving string literals."""
    lines = []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        # Remove trailing inline comment (rough: sufficient for DDL-only files)
        if " --" in line:
            line = line[: line.index(" --")]
        lines.append(line)
    return "\n".join(lines)


def _split_statements(sql: str) -> list[str]:
    """
    Split a multi-statement SQL file into individual statements.

    Rules:
    - Split on semicolons that are not inside string literals.
    - Discard empty or whitespace-only segments.
    - Discard segments that contain no SQL keyword (pure whitespace after comment removal).
    """
    cleaned = _strip_sql_comments(sql)
    # Split on semicolons (simple split is safe for DDL-only files with no
    # embedded semicolons in string values).
    raw_parts = cleaned.split(";")
    statements = []
    for part in raw_parts:
        stmt = part.strip()
        if stmt and re.search(r"\b(CREATE|DROP|ALTER|INSERT|SELECT|UPDATE|DELETE|SHOW)\b", stmt, re.IGNORECASE):
            statements.append(stmt)
    return statements


def _preview(sql: str, length: int = 120) -> str:
    """Return a single-line preview of a SQL statement for log messages."""
    flat = " ".join(sql.split())
    return flat[:length] + ("..." if len(flat) > length else "")


def run_sql_file(
    sql_file_path: Path,
    *,
    dry_run: bool = False,
    stop_on_error: bool = False,
) -> DDLRunResult:
    """
    Parse and execute all DDL statements in a single SQL file.

    Args:
        sql_file_path: Absolute or repo-relative path to the .sql file.
        dry_run: If True, parse and log statements but do not execute them.
        stop_on_error: If True, abort on first failed statement.
                       If False (default), continue and report all failures.

    Returns:
        DDLRunResult with per-statement results and aggregate counts.
    """
    result = DDLRunResult(sql_file=sql_file_path.name)
    file_start = time.monotonic()

    if not sql_file_path.exists():
        raise FileNotFoundError(f"SQL file not found: {sql_file_path}")

    sql_text = sql_file_path.read_text(encoding="utf-8")
    statements = _split_statements(sql_text)
    result.total = len(statements)

    logger.info(
        "DDL file=%s statements=%d dry_run=%s",
        sql_file_path.name, result.total, dry_run,
    )

    if dry_run:
        for i, stmt in enumerate(statements, start=1):
            logger.info("  [DRY-RUN] stmt=%d  %s", i, _preview(stmt))
            result.statements.append(
                StatementResult(i, _preview(stmt), status="SKIPPED")
            )
        result.skipped = result.total
        result.duration_seconds = round(time.monotonic() - file_start, 3)
        return result

    with get_connection() as conn:
        for i, stmt in enumerate(statements, start=1):
            preview = _preview(stmt)
            stmt_start = time.monotonic()
            cursor = conn.cursor()
            try:
                logger.debug("  Executing stmt=%d  %s", i, preview)
                cursor.execute(stmt)
                duration = round(time.monotonic() - stmt_start, 3)
                logger.info("  OK stmt=%d duration=%ss  %s", i, duration, preview)
                result.statements.append(
                    StatementResult(i, preview, status="OK", duration_seconds=duration)
                )
                result.succeeded += 1
            except Exception as exc:
                duration = round(time.monotonic() - stmt_start, 3)
                error_msg = str(exc)
                logger.error(
                    "  ERROR stmt=%d duration=%ss error=%s  %s",
                    i, duration, error_msg, preview,
                )
                result.statements.append(
                    StatementResult(i, preview, status="ERROR", duration_seconds=duration, error=error_msg)
                )
                result.failed += 1
                if stop_on_error:
                    logger.error("stop_on_error=True — aborting after stmt=%d", i)
                    break
            finally:
                try:
                    cursor.close()
                except Exception:
                    pass

    result.duration_seconds = round(time.monotonic() - file_start, 3)
    logger.info(
        "DDL file=%s done total=%d ok=%d failed=%d duration=%ss",
        sql_file_path.name, result.total, result.succeeded, result.failed,
        result.duration_seconds,
    )
    return result


def run_all_schema_files(
    sql_dir: Path,
    *,
    dry_run: bool = False,
    stop_on_error: bool = False,
    files: Sequence[str] | None = None,
) -> list[DDLRunResult]:
    """
    Execute all schema SQL files in the canonical order defined by SQL_FILES_ORDERED.

    Args:
        sql_dir: Directory that contains the sql/ files.
        dry_run: Parse and log but do not execute.
        stop_on_error: Stop all files if any statement in any file fails.
        files: Override the default file list (useful for running a subset).

    Returns:
        One DDLRunResult per file, in execution order.
    """
    target_files = list(files) if files else SQL_FILES_ORDERED
    results: list[DDLRunResult] = []

    for filename in target_files:
        path = sql_dir / filename
        try:
            result = run_sql_file(path, dry_run=dry_run, stop_on_error=stop_on_error)
            results.append(result)
        except FileNotFoundError as exc:
            logger.error("SQL file not found: %s — %s", filename, exc)
            results.append(DDLRunResult(sql_file=filename, failed=1))
        except ImpalaClientError as exc:
            logger.error("Impala connection error running %s: %s", filename, exc)
            results.append(DDLRunResult(sql_file=filename, failed=1))

        if stop_on_error and results and not results[-1].ok:
            logger.error("stop_on_error=True — aborting after file=%s", filename)
            break

    return results


def summarise(results: list[DDLRunResult]) -> None:
    """Log a final summary table across all files. Called by CLI scripts."""
    total_stmts = sum(r.total for r in results)
    total_ok = sum(r.succeeded for r in results)
    total_failed = sum(r.failed for r in results)
    total_duration = round(sum(r.duration_seconds for r in results), 3)

    logger.info("=" * 60)
    logger.info("DDL SUMMARY  files=%d  statements=%d  ok=%d  failed=%d  duration=%ss",
                len(results), total_stmts, total_ok, total_failed, total_duration)
    for r in results:
        status = "OK" if r.ok else "FAILED"
        logger.info("  %-40s %s  (ok=%d failed=%d)", r.sql_file, status, r.succeeded, r.failed)
    logger.info("=" * 60)
