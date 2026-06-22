"""
ML Training Service — SK-ML3

Reads from ml_feature.workforce_feature_store, trains two model variants,
logs parameters and metrics to MLflow (CAI Experiments), saves artifacts.

Models:
  baseline  — Rolling-mean naive forecast (7-day rolling mean of lag_7).
              No external libraries needed; always runnable.
  lgbm      — LightGBM regressor on all lag/rolling/calendar/trend features.
              Falls back to baseline gracefully if LightGBM is unavailable.

Experiment tracking (rules.md R12):
  Parameters: model_name, model_version, feature_set_version,
              train_start_date, train_end_date, eval_start_date
  Metrics:    mae, rmse, mape, train_duration_seconds
  Artifact:   pickled model saved to FILE_STORAGE_PATH/models/<run_id>/

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

import math
import os
import pickle
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import mlflow

from src.common.logging import get_logger
from src.config.settings import get_settings
from src.impala.client import execute_query

logger = get_logger(__name__)

# Hold-out evaluation window: last N days of the training dataset.
EVAL_DAYS = 30

FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14",
    "rolling_mean_7", "rolling_std_7", "rolling_mean_14", "rolling_mean_30",
    "day_of_week", "week_of_year", "month", "is_holiday",
    "trend", "seasonality_fourier_sin_1", "seasonality_fourier_cos_1",
]
TARGET_COL = "active_workforce"


@dataclass
class TrainResult:
    model_name: str
    model_version: str
    feature_set_version: str
    train_start_date: str
    train_end_date: str
    eval_start_date: str
    mae: float
    rmse: float
    mape: float
    train_duration_seconds: float
    artifact_path: str
    mlflow_run_id: str
    train_rows: int
    eval_rows: int
    unit_ids: list[str] = field(default_factory=list)


def run(
    unit_ids: list[str] | None = None,
    feature_set_version: str = "v1",
    experiment_name: str = "workforce_forecast",
    model_name: str = "lgbm",
) -> TrainResult:
    """
    Train a forecasting model and log to MLflow.

    Args:
        unit_ids:            Filter to specific units. None = all units.
        feature_set_version: Feature version tag to filter from feature store.
        experiment_name:     MLflow experiment name (maps to CAI Experiments).
        model_name:          'lgbm' or 'baseline'.

    Returns:
        TrainResult with all metrics and artifact path.

    Raises:
        ImpalaClientError: on Impala read failure.
        RuntimeError:      if no training data is found.
    """
    rows = _read_features(unit_ids, feature_set_version)
    if not rows:
        raise RuntimeError(
            f"No feature rows found for units={unit_ids} version={feature_set_version}. "
            "Run the transform job first."
        )

    rows.sort(key=lambda r: (str(r["unit_id"]), str(r["activity_date"])))
    all_units = sorted({str(r["unit_id"]) for r in rows})
    train_start = str(rows[0]["activity_date"])[:10]
    train_end = str(rows[-1]["activity_date"])[:10]

    # Temporal split: hold out the last EVAL_DAYS dates across all units
    all_dates = sorted({str(r["activity_date"])[:10] for r in rows})
    split_date = all_dates[-EVAL_DAYS] if len(all_dates) > EVAL_DAYS else all_dates[0]

    train_rows = [r for r in rows if str(r["activity_date"])[:10] < split_date]
    eval_rows  = [r for r in rows if str(r["activity_date"])[:10] >= split_date]

    logger.info(
        "train split train_rows=%d eval_rows=%d split_date=%s",
        len(train_rows), len(eval_rows), split_date,
    )

    if not train_rows:
        raise RuntimeError("Train split is empty — need more historical data.")

    t_start = time.monotonic()
    model = _fit(model_name, train_rows)
    train_duration = time.monotonic() - t_start

    mae, rmse, mape = _evaluate(model, model_name, eval_rows)
    model_version = _make_version(model_name)

    logger.info(
        "train model=%s version=%s mae=%.4f rmse=%.4f mape=%.4f%% duration=%.1fs",
        model_name, model_version, mae, rmse, mape * 100, train_duration,
    )

    artifact_path = _save_artifact(model, model_version)
    run_id = _log_mlflow(
        experiment_name=experiment_name,
        model_name=model_name,
        model_version=model_version,
        feature_set_version=feature_set_version,
        train_start_date=train_start,
        train_end_date=train_end,
        eval_start_date=split_date,
        mae=mae,
        rmse=rmse,
        mape=mape,
        train_duration=train_duration,
        artifact_path=artifact_path,
    )

    return TrainResult(
        model_name=model_name,
        model_version=model_version,
        feature_set_version=feature_set_version,
        train_start_date=train_start,
        train_end_date=train_end,
        eval_start_date=split_date,
        mae=mae,
        rmse=rmse,
        mape=mape,
        train_duration_seconds=round(train_duration, 3),
        artifact_path=artifact_path,
        mlflow_run_id=run_id,
        train_rows=len(train_rows),
        eval_rows=len(eval_rows),
        unit_ids=all_units,
    )


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _read_features(
    unit_ids: list[str] | None,
    feature_set_version: str,
) -> list[dict[str, Any]]:
    clauses = ["feature_set_version = %s"]
    params: list[Any] = [feature_set_version]

    if unit_ids:
        placeholders = ", ".join(["%s"] * len(unit_ids))
        clauses.append(f"unit_id IN ({placeholders})")
        params.extend(unit_ids)

    where = " AND ".join(clauses)
    sql = f"""
        SELECT unit_id, activity_date, {", ".join(FEATURE_COLS)}, {TARGET_COL}
        FROM ml_feature.workforce_feature_store
        WHERE {where}
        ORDER BY unit_id, activity_date ASC
    """
    return execute_query(sql, tuple(params))


# ---------------------------------------------------------------------------
# Model fit
# ---------------------------------------------------------------------------

def _fit(model_name: str, train_rows: list[dict[str, Any]]) -> Any:
    if model_name == "lgbm":
        return _fit_lgbm(train_rows)
    return _fit_baseline(train_rows)


def _fit_baseline(train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Naive baseline: predict using the rolling_mean_7 feature directly.

    No actual fitting — the model is just a record of the strategy.
    This always works regardless of installed libraries.
    """
    logger.info("fitting baseline model (rolling_mean_7 passthrough)")
    return {"type": "baseline", "feature": "rolling_mean_7"}


def _fit_lgbm(train_rows: list[dict[str, Any]]) -> Any:
    try:
        import lightgbm as lgb
    except ImportError:
        logger.warning("LightGBM not installed — falling back to baseline")
        return _fit_baseline(train_rows)

    X = [[_safe_float(r.get(c)) for c in FEATURE_COLS] for r in train_rows]
    y = [float(r[TARGET_COL]) for r in train_rows]

    params = {
        "objective": "regression",
        "metric": "mae",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
        "verbose": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(X, y, feature_name=FEATURE_COLS)
    logger.info("lgbm fit complete n_estimators=%d", params["n_estimators"])
    return model


# ---------------------------------------------------------------------------
# Prediction helpers used by evaluate and score
# ---------------------------------------------------------------------------

def predict(model: Any, model_name: str, feature_row: dict[str, Any]) -> float:
    """Predict active_workforce for a single feature row."""
    if isinstance(model, dict) and model.get("type") == "baseline":
        return float(feature_row.get("rolling_mean_7") or 0.0)
    # LightGBM
    X = [[_safe_float(feature_row.get(c)) for c in FEATURE_COLS]]
    return float(model.predict(X)[0])


def predict_batch(model: Any, model_name: str, rows: list[dict[str, Any]]) -> list[float]:
    if not rows:
        return []
    if isinstance(model, dict) and model.get("type") == "baseline":
        return [float(r.get("rolling_mean_7") or 0.0) for r in rows]
    X = [[_safe_float(r.get(c)) for c in FEATURE_COLS] for r in rows]
    return [float(v) for v in model.predict(X)]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _evaluate(
    model: Any,
    model_name: str,
    eval_rows: list[dict[str, Any]],
) -> tuple[float, float, float]:
    """Return (MAE, RMSE, MAPE). MAPE uses 1.0 floor to avoid division by zero."""
    if not eval_rows:
        return 0.0, 0.0, 0.0

    preds = predict_batch(model, model_name, eval_rows)
    actuals = [float(r[TARGET_COL]) for r in eval_rows]

    n = len(actuals)
    mae  = sum(abs(p - a) for p, a in zip(preds, actuals)) / n
    rmse = math.sqrt(sum((p - a) ** 2 for p, a in zip(preds, actuals)) / n)
    mape = sum(abs(p - a) / max(abs(a), 1.0) for p, a in zip(preds, actuals)) / n

    return mae, rmse, mape


# ---------------------------------------------------------------------------
# Artifact persistence
# ---------------------------------------------------------------------------

def _save_artifact(model: Any, model_version: str) -> str:
    s = get_settings()
    model_dir = os.path.join(s.file_storage_path, "models", model_version)
    os.makedirs(model_dir, exist_ok=True)
    artifact_path = os.path.join(model_dir, "model.pkl")
    with open(artifact_path, "wb") as f:
        pickle.dump(model, f)
    logger.info("artifact saved path=%s", artifact_path)
    return artifact_path


def load_artifact(artifact_path: str) -> Any:
    """Load a pickled model from disk. Used by the scoring service."""
    with open(artifact_path, "rb") as f:
        return pickle.load(f)


def _make_version(model_name: str) -> str:
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    return f"forecast-{model_name}-{ts}"


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------

def _log_mlflow(
    experiment_name: str,
    model_name: str,
    model_version: str,
    feature_set_version: str,
    train_start_date: str,
    train_end_date: str,
    eval_start_date: str,
    mae: float,
    rmse: float,
    mape: float,
    train_duration: float,
    artifact_path: str,
) -> str:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=model_version) as run:
        mlflow.log_params({
            "model_name": model_name,
            "model_version": model_version,
            "feature_set_version": feature_set_version,
            "train_start_date": train_start_date,
            "train_end_date": train_end_date,
            "eval_start_date": eval_start_date,
        })
        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "train_duration_seconds": train_duration,
        })
        mlflow.log_artifact(artifact_path, artifact_path="model")
        run_id = run.info.run_id

    logger.info("mlflow logged experiment=%s run_id=%s", experiment_name, run_id)
    return run_id


def _safe_float(v: Any) -> float:
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
