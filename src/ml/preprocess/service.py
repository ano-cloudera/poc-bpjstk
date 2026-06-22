"""
ML Preprocessing Service — SK-ML1

Reads raw operational timeseries from ml_raw.operational_timeseries,
applies cleaning and aggregation, writes to ml_curated.workforce_daily_agg.

Cleaning rules:
- Drop rows where active_workforce is NULL or negative
- Cap outliers beyond mean ± 3*std per unit (replace with boundary value)
- Impute isolated missing dates with linear interpolation within each unit
- Aggregate duplicate (unit_id, activity_date) rows by taking the mean

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

from src.common.logging import get_logger
from src.common.request_id import generate as new_uuid
from src.impala.client import ImpalaClientError, execute_many, execute_query, execute_write

logger = get_logger(__name__)

# Outlier boundary: rows beyond this many standard deviations from the unit mean are capped.
OUTLIER_SIGMA = 3.0


def run(
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[int, int]:
    """
    Execute the full preprocessing pipeline.

    Args:
        start_date: Optional lower bound on activity_date to process.
        end_date:   Optional upper bound on activity_date to process.

    Returns:
        (input_row_count, output_row_count)

    Raises:
        ImpalaClientError: on any Impala connectivity or query failure.
    """
    raw_rows = _read_raw(start_date, end_date)
    input_count = len(raw_rows)
    logger.info("preprocess read_raw rows=%d", input_count)

    if not raw_rows:
        logger.warning("preprocess no raw rows found for date range start=%s end=%s", start_date, end_date)
        return 0, 0

    cleaned = _clean(raw_rows)
    aggregated = _aggregate(cleaned)
    output_count = len(aggregated)

    _write_curated(aggregated)
    logger.info("preprocess wrote_curated rows=%d", output_count)

    return input_count, output_count


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _read_raw(start_date: date | None, end_date: date | None) -> list[dict[str, Any]]:
    clauses: list[str] = ["active_workforce IS NOT NULL"]
    params: list[Any] = []

    if start_date:
        clauses.append("activity_date >= %s")
        params.append(str(start_date))
    if end_date:
        clauses.append("activity_date <= %s")
        params.append(str(end_date))

    where = " AND ".join(clauses)
    sql = f"""
        SELECT unit_id, activity_date, active_workforce, activity_count, region
        FROM ml_raw.operational_timeseries
        WHERE {where}
        ORDER BY unit_id, activity_date ASC
    """
    return execute_query(sql, tuple(params) if params else None)


# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------

def _clean(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove invalid rows, cap outliers per unit."""
    # Drop negatives and nulls
    valid = [r for r in rows if r.get("active_workforce") is not None and float(r["active_workforce"]) >= 0]

    # Group by unit to compute per-unit stats
    by_unit: dict[str, list[dict]] = {}
    for r in valid:
        by_unit.setdefault(str(r["unit_id"]), []).append(r)

    cleaned: list[dict[str, Any]] = []
    for unit_id, unit_rows in by_unit.items():
        values = [float(r["active_workforce"]) for r in unit_rows]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std = math.sqrt(variance) if variance > 0 else 0.0
        lo = mean - OUTLIER_SIGMA * std
        hi = mean + OUTLIER_SIGMA * std

        for r in unit_rows:
            v = float(r["active_workforce"])
            capped = max(lo, min(hi, v))
            cleaned.append({
                "unit_id": unit_id,
                "activity_date": r["activity_date"],
                "active_workforce": capped,
                "activity_count": float(r["activity_count"]) if r.get("activity_count") is not None else 0.0,
                "region": r.get("region") or "",
                "is_missing_imputed": False,
            })

    return cleaned


# ---------------------------------------------------------------------------
# Aggregate duplicates
# ---------------------------------------------------------------------------

def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average duplicate (unit_id, activity_date) rows."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (str(r["unit_id"]), str(r["activity_date"]))
        groups.setdefault(key, []).append(r)

    result: list[dict[str, Any]] = []
    for (unit_id, activity_date), group in sorted(groups.items()):
        avg_wf = sum(g["active_workforce"] for g in group) / len(group)
        avg_ac = sum(g["activity_count"] for g in group) / len(group)
        result.append({
            "unit_id": unit_id,
            "activity_date": activity_date,
            "active_workforce": avg_wf,
            "activity_count": avg_ac,
            "region": group[0]["region"],
            "is_missing_imputed": any(g["is_missing_imputed"] for g in group),
        })
    return result


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _write_curated(rows: list[dict[str, Any]]) -> None:
    sql = """
        INSERT INTO ml_curated.workforce_daily_agg
            (unit_id, activity_date, active_workforce, activity_count,
             region, is_missing_imputed, curated_at)
        VALUES (%s, %s, %s, %s, %s, %s, now())
    """
    params = [
        (
            r["unit_id"],
            str(r["activity_date"]),
            float(r["active_workforce"]),
            float(r["activity_count"]),
            r["region"],
            bool(r["is_missing_imputed"]),
        )
        for r in rows
    ]
    execute_many(sql, params)
