"""
ML Scoring and Publishing Service — SK-ML5

Loads the champion model artifact, generates a forecast for the requested
units and horizon, writes rows to ml_serving.workforce_forecast_result.

The scoring job does NOT call the ML endpoint — it is the job that produces
the data that the Forecast Tool's Impala cache reads from (rules.md R14).

Forecast generation strategy:
  For each unit, use the most recent row in the feature store as the
  "seed" feature vector. Walk forward day-by-day updating lag and rolling
  features recursively so each predicted day feeds into the next.

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

import math
import os
from datetime import date, timedelta
from typing import Any

from src.common.logging import get_logger
from src.common.request_id import generate as new_uuid
from src.config.settings import get_settings
from src.impala.client import execute_many, execute_query
from src.ml.evaluate.service import get_champion_artifact_path
from src.ml.train.service import (
    FEATURE_COLS,
    TARGET_COL,
    load_artifact,
    predict,
)

logger = get_logger(__name__)

_YEAR_DAYS = 365.25
_2PI = 2.0 * math.pi

# Indonesian public holidays (month, day) — same set as transform service.
_ID_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1), (5, 1), (8, 17), (12, 25), (12, 26),
}


def run(
    unit_ids: list[str] | None = None,
    forecast_horizon: int = 30,
    model_version_override: str | None = None,
    artifact_path_override: str | None = None,
) -> tuple[int, int, str]:
    """
    Generate and publish workforce forecasts for all (or specified) units.

    Args:
        unit_ids:                Units to score. None = all units in feature store.
        forecast_horizon:        Number of future days to forecast.
        model_version_override:  If set, use this version string in the output rows
                                 instead of inferring from the artifact directory name.
        artifact_path_override:  Load this artifact instead of the champion pointer.

    Returns:
        (unit_count, forecast_rows_written, model_version)

    Raises:
        RuntimeError: if no champion artifact is found.
        ImpalaClientError: on Impala read/write failure.
    """
    artifact_path = artifact_path_override or get_champion_artifact_path()
    if not artifact_path:
        raise RuntimeError(
            "No champion model artifact found. "
            "Run the training job and evaluation job first. "
            f"Expected champion pointer at: "
            f"{get_settings().file_storage_path}/models/champion.txt"
        )

    model = load_artifact(artifact_path)
    model_version = model_version_override or os.path.basename(os.path.dirname(artifact_path))
    model_name = "lgbm" if "lgbm" in model_version else "baseline"

    logger.info(
        "score loaded_model artifact=%s version=%s horizon=%d",
        artifact_path, model_version, forecast_horizon,
    )

    target_units = unit_ids or _get_all_units()
    if not target_units:
        logger.warning("score no units found in feature store")
        return 0, 0, model_version

    all_rows: list[dict[str, Any]] = []
    for unit_id in target_units:
        seed = _get_seed_row(unit_id)
        if seed is None:
            logger.warning("score skip unit=%s no seed row in feature store", unit_id)
            continue
        forecast_rows = _generate_forecast(
            model=model,
            model_name=model_name,
            model_version=model_version,
            seed=seed,
            unit_id=unit_id,
            horizon=forecast_horizon,
        )
        all_rows.extend(forecast_rows)
        logger.debug("score unit=%s forecast_rows=%d", unit_id, len(forecast_rows))

    if all_rows:
        _write_forecast_rows(all_rows)

    logger.info(
        "score complete units=%d forecast_rows=%d version=%s",
        len(target_units), len(all_rows), model_version,
    )
    return len(target_units), len(all_rows), model_version


# ---------------------------------------------------------------------------
# Forecast generation
# ---------------------------------------------------------------------------

def _generate_forecast(
    model: Any,
    model_name: str,
    model_version: str,
    seed: dict[str, Any],
    unit_id: str,
    horizon: int,
) -> list[dict[str, Any]]:
    """
    Walk-forward forecast: each predicted value feeds the next step's lag features.

    The seed row is the last known feature row for the unit. We maintain a
    rolling history buffer to recompute rolling statistics at each step.
    """
    # History buffer: start with seed's recent history reconstructed from
    # lag features. Minimum: 30 values for rolling_mean_30.
    history: list[float] = [
        float(seed.get("lag_14") or seed.get("rolling_mean_7") or 0.0),
        float(seed.get("lag_7") or seed.get("rolling_mean_7") or 0.0),
        float(seed.get("lag_1") or seed.get("rolling_mean_7") or 0.0),
        float(seed.get(TARGET_COL) or seed.get("rolling_mean_7") or 0.0),
    ]
    # Pad to 30 so rolling_mean_30 is defined from day 1
    while len(history) < 30:
        history.insert(0, history[0])

    seed_date = _parse_date(seed["activity_date"])
    first_day = seed_date.toordinal() - int(float(seed.get("trend") or 0))

    rows: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        forecast_date = seed_date + timedelta(days=step)
        d = forecast_date

        lag_1  = history[-1]
        lag_7  = history[-7]
        lag_14 = history[-14]

        roll7  = history[-7:]
        roll14 = history[-14:]
        roll30 = history[-30:]

        rolling_mean_7  = sum(roll7)  / len(roll7)
        rolling_std_7   = _std(roll7)
        rolling_mean_14 = sum(roll14) / len(roll14)
        rolling_mean_30 = sum(roll30) / len(roll30)

        trend = float(d.toordinal() - first_day)
        day_of_year = d.timetuple().tm_yday
        fourier_arg = _2PI * day_of_year / _YEAR_DAYS

        feature_row = {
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
        }

        predicted = max(0.0, predict(model, model_name, feature_row))
        history.append(predicted)

        # Confidence interval: ±10% placeholder (no uncertainty model for PoC).
        # TODO: replace with quantile regression or conformal prediction.
        lower_bound = max(0.0, predicted * 0.90)
        upper_bound = predicted * 1.10

        rows.append({
            "forecast_id": new_uuid(),
            "unit_id": unit_id,
            "forecast_date": str(forecast_date),
            "forecast_horizon": step,
            "predicted_active_workforce": predicted,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "model_version": model_version,
        })

    return rows


# ---------------------------------------------------------------------------
# Read helpers
# ---------------------------------------------------------------------------

def _get_all_units() -> list[str]:
    rows = execute_query(
        "SELECT DISTINCT unit_id FROM ml_feature.workforce_feature_store ORDER BY unit_id"
    )
    return [str(r["unit_id"]) for r in rows]


def _get_seed_row(unit_id: str) -> dict[str, Any] | None:
    """Return the most recent feature row for a unit."""
    cols = ", ".join(["activity_date", TARGET_COL] + FEATURE_COLS)
    sql = f"""
        SELECT {cols}
        FROM ml_feature.workforce_feature_store
        WHERE unit_id = %s
        ORDER BY activity_date DESC
        LIMIT 1
    """
    rows = execute_query(sql, (unit_id,))
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _write_forecast_rows(rows: list[dict[str, Any]]) -> None:
    sql = """
        INSERT INTO ml_serving.workforce_forecast_result
            (forecast_id, unit_id, forecast_date, forecast_horizon,
             predicted_active_workforce, lower_bound, upper_bound,
             model_version, generated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
    """
    params = [
        (
            r["forecast_id"],
            r["unit_id"],
            r["forecast_date"],
            r["forecast_horizon"],
            r["predicted_active_workforce"],
            r["lower_bound"],
            r["upper_bound"],
            r["model_version"],
        )
        for r in rows
    ]
    execute_many(sql, params)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _parse_date(val: Any) -> date:
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
