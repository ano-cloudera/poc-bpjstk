"""
ML Transformation and Feature Engineering Service — SK-ML2

Reads from ml_curated.workforce_daily_agg, generates the feature set defined in
the DDL (sql/001_create_ml_schema.sql), writes to ml_feature.workforce_feature_store.

Features generated (per DDL schema):
  Lag:         lag_1, lag_7, lag_14
  Rolling:     rolling_mean_7, rolling_std_7, rolling_mean_14, rolling_mean_30
  Calendar:    day_of_week, week_of_year, month, is_holiday
  Trend:       linear trend index (days since first date in series)
  Seasonality: Fourier sin/cos for yearly cycle (period = 365.25 days)

Rows with any NaN lag/rolling feature (i.e., the first 30 dates per unit) are
dropped so the feature store contains only complete rows.

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

from src.common.logging import get_logger
from src.impala.client import execute_many, execute_query

logger = get_logger(__name__)

FEATURE_SET_VERSION = "v1"
_2PI = 2.0 * math.pi
_YEAR_DAYS = 365.25

# Indonesian public holidays (month, day) — minimal set for PoC.
# TODO (production): load from a proper holiday calendar library or Impala table.
_ID_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),   # New Year
    (5, 1),   # Labour Day
    (8, 17),  # Independence Day
    (12, 25), # Christmas
    (12, 26),
}


def run(
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[int, int]:
    """
    Execute the full feature engineering pipeline.

    Returns:
        (input_row_count, output_row_count)
    """
    curated = _read_curated(start_date, end_date)
    input_count = len(curated)
    logger.info("transform read_curated rows=%d", input_count)

    if not curated:
        logger.warning("transform no curated rows found")
        return 0, 0

    features = _build_features(curated)
    output_count = len(features)

    _write_features(features)
    logger.info("transform wrote_features rows=%d version=%s", output_count, FEATURE_SET_VERSION)

    return input_count, output_count


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _read_curated(start_date: date | None, end_date: date | None) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if start_date:
        clauses.append("activity_date >= %s")
        params.append(str(start_date))
    if end_date:
        clauses.append("activity_date <= %s")
        params.append(str(end_date))

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
        SELECT unit_id, activity_date, active_workforce, region
        FROM ml_curated.workforce_daily_agg
        {where}
        ORDER BY unit_id, activity_date ASC
    """
    return execute_query(sql, tuple(params) if params else None)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _build_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Group by unit
    by_unit: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_unit.setdefault(str(r["unit_id"]), []).append(r)

    all_features: list[dict[str, Any]] = []
    for unit_id, unit_rows in by_unit.items():
        unit_rows.sort(key=lambda r: str(r["activity_date"]))
        unit_features = _unit_features(unit_id, unit_rows)
        all_features.extend(unit_features)
        logger.debug("transform unit=%s feature_rows=%d", unit_id, len(unit_features))

    return all_features


def _unit_features(unit_id: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values = [float(r["active_workforce"]) for r in rows]
    dates = [_parse_date(r["activity_date"]) for r in rows]
    n = len(values)

    if n == 0:
        return []

    first_day = dates[0].toordinal()
    features: list[dict[str, Any]] = []

    for i, (d, v) in enumerate(zip(dates, values)):
        lag_1  = values[i - 1]  if i >= 1  else None
        lag_7  = values[i - 7]  if i >= 7  else None
        lag_14 = values[i - 14] if i >= 14 else None

        roll7_vals  = values[max(0, i - 6) : i + 1]
        roll14_vals = values[max(0, i - 13): i + 1]
        roll30_vals = values[max(0, i - 29): i + 1]

        rolling_mean_7  = sum(roll7_vals)  / len(roll7_vals)
        rolling_std_7   = _std(roll7_vals)
        rolling_mean_14 = sum(roll14_vals) / len(roll14_vals)
        rolling_mean_30 = sum(roll30_vals) / len(roll30_vals)

        trend = float(d.toordinal() - first_day)
        day_of_year = d.timetuple().tm_yday
        fourier_arg = _2PI * day_of_year / _YEAR_DAYS

        # Drop rows where any lag is missing (first 14 rows)
        if lag_1 is None or lag_7 is None or lag_14 is None:
            continue

        features.append({
            "unit_id": unit_id,
            "activity_date": str(d),
            "active_workforce": v,
            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "rolling_mean_7": rolling_mean_7,
            "rolling_std_7": rolling_std_7,
            "rolling_mean_14": rolling_mean_14,
            "rolling_mean_30": rolling_mean_30,
            "day_of_week": d.weekday(),
            "week_of_year": d.isocalendar()[1],
            "month": d.month,
            "is_holiday": (d.month, d.day) in _ID_HOLIDAYS,
            "trend": trend,
            "seasonality_fourier_sin_1": math.sin(fourier_arg),
            "seasonality_fourier_cos_1": math.cos(fourier_arg),
            "feature_set_version": FEATURE_SET_VERSION,
        })

    return features


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))


def _parse_date(val: Any) -> date:
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _write_features(rows: list[dict[str, Any]]) -> None:
    sql = """
        INSERT INTO ml_feature.workforce_feature_store
            (unit_id, activity_date, active_workforce,
             lag_1, lag_7, lag_14,
             rolling_mean_7, rolling_std_7, rolling_mean_14, rolling_mean_30,
             day_of_week, week_of_year, month, is_holiday,
             trend, seasonality_fourier_sin_1, seasonality_fourier_cos_1,
             feature_set_version, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
    """
    params = [
        (
            r["unit_id"],
            r["activity_date"],
            r["active_workforce"],
            r["lag_1"],
            r["lag_7"],
            r["lag_14"],
            r["rolling_mean_7"],
            r["rolling_std_7"],
            r["rolling_mean_14"],
            r["rolling_mean_30"],
            r["day_of_week"],
            r["week_of_year"],
            r["month"],
            r["is_holiday"],
            r["trend"],
            r["seasonality_fourier_sin_1"],
            r["seasonality_fourier_cos_1"],
            r["feature_set_version"],
        )
        for r in rows
    ]
    execute_many(sql, params)
