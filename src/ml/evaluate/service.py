"""
ML Evaluation Service — SK-ML4

Loads candidate model artifacts from disk, evaluates them on a held-out
evaluation period read from ml_feature.workforce_feature_store, logs all
metrics to MLflow, and selects the best model by MAE.

After selection, the winning artifact path is written to a plain-text
"champion" pointer file: FILE_STORAGE_PATH/models/champion.txt.
The scoring job reads this pointer to know which artifact to load.

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from typing import Any

import mlflow

from src.common.logging import get_logger
from src.config.settings import get_settings
from src.impala.client import execute_query
from src.ml.train.service import (
    EVAL_DAYS,
    FEATURE_COLS,
    TARGET_COL,
    _evaluate,
    load_artifact,
)

logger = get_logger(__name__)

CHAMPION_FILENAME = "champion.txt"


@dataclass
class EvalResult:
    model_version: str
    artifact_path: str
    mae: float
    rmse: float
    mape: float
    eval_rows: int
    eval_start_date: str
    eval_end_date: str
    mlflow_run_id: str
    is_champion: bool = False


def run(
    candidate_artifact_paths: list[str],
    unit_ids: list[str] | None = None,
    feature_set_version: str = "v1",
    experiment_name: str = "workforce_forecast",
) -> EvalResult:
    """
    Evaluate all candidate artifacts and promote the best one as champion.

    Args:
        candidate_artifact_paths: List of absolute paths to pickled model artifacts.
        unit_ids:                 Restrict evaluation to these units. None = all.
        feature_set_version:      Feature version to load from feature store.
        experiment_name:          MLflow experiment to log evaluation runs to.

    Returns:
        EvalResult for the champion model.

    Raises:
        RuntimeError: if no evaluation data is found or no candidates given.
    """
    if not candidate_artifact_paths:
        raise RuntimeError("No candidate artifact paths provided.")

    eval_rows = _read_eval_rows(unit_ids, feature_set_version)
    if not eval_rows:
        raise RuntimeError(
            "No evaluation rows found. Ensure the transform job has run and "
            f"feature_set_version='{feature_set_version}' exists."
        )

    eval_dates = sorted({str(r["activity_date"])[:10] for r in eval_rows})
    eval_start = eval_dates[0]
    eval_end = eval_dates[-1]
    logger.info(
        "evaluate eval_rows=%d eval_start=%s eval_end=%s candidates=%d",
        len(eval_rows), eval_start, eval_end, len(candidate_artifact_paths),
    )

    results: list[EvalResult] = []
    for artifact_path in candidate_artifact_paths:
        result = _evaluate_candidate(
            artifact_path=artifact_path,
            eval_rows=eval_rows,
            eval_start=eval_start,
            eval_end=eval_end,
            experiment_name=experiment_name,
        )
        results.append(result)
        logger.info(
            "evaluate candidate=%s mae=%.4f rmse=%.4f mape=%.4f%%",
            artifact_path, result.mae, result.rmse, result.mape * 100,
        )

    champion = min(results, key=lambda r: r.mae)
    champion.is_champion = True
    _write_champion_pointer(champion.artifact_path)

    logger.info(
        "evaluate champion=%s mae=%.4f",
        champion.artifact_path, champion.mae,
    )
    return champion


def get_champion_artifact_path() -> str | None:
    """
    Return the artifact path of the current champion, or None if not set.

    Used by the scoring job to locate the model without needing to know
    the run ID or version explicitly.
    """
    pointer = _champion_pointer_path()
    if not os.path.exists(pointer):
        return None
    with open(pointer) as f:
        path = f.read().strip()
    return path if path else None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_eval_rows(
    unit_ids: list[str] | None,
    feature_set_version: str,
) -> list[dict[str, Any]]:
    """Read the most recent EVAL_DAYS dates from the feature store."""
    clauses = ["feature_set_version = %s"]
    params: list[Any] = [feature_set_version]

    if unit_ids:
        placeholders = ", ".join(["%s"] * len(unit_ids))
        clauses.append(f"unit_id IN ({placeholders})")
        params.extend(unit_ids)

    where = " AND ".join(clauses)
    # Subquery to get the last EVAL_DAYS distinct dates across the dataset
    sql = f"""
        SELECT unit_id, activity_date, {", ".join(FEATURE_COLS)}, {TARGET_COL}
        FROM ml_feature.workforce_feature_store
        WHERE {where}
          AND activity_date >= (
              SELECT MIN(d) FROM (
                  SELECT activity_date AS d
                  FROM ml_feature.workforce_feature_store
                  WHERE {where}
                  ORDER BY activity_date DESC
                  LIMIT {EVAL_DAYS}
              ) t
          )
        ORDER BY unit_id, activity_date ASC
    """
    # params appears twice (once per WHERE clause)
    return execute_query(sql, tuple(params) + tuple(params))


def _evaluate_candidate(
    artifact_path: str,
    eval_rows: list[dict[str, Any]],
    eval_start: str,
    eval_end: str,
    experiment_name: str,
) -> EvalResult:
    model = load_artifact(artifact_path)
    model_version = os.path.basename(os.path.dirname(artifact_path))

    # Infer model_name from version string (e.g., "forecast-lgbm-...")
    model_name = "lgbm" if "lgbm" in model_version else "baseline"

    mae, rmse, mape = _evaluate(model, model_name, eval_rows)

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=f"eval-{model_version}") as run:
        mlflow.log_params({
            "model_version": model_version,
            "artifact_path": artifact_path,
            "eval_start_date": eval_start,
            "eval_end_date": eval_end,
            "eval_row_count": len(eval_rows),
        })
        mlflow.log_metrics({
            "eval_mae": mae,
            "eval_rmse": rmse,
            "eval_mape": mape,
        })
        run_id = run.info.run_id

    return EvalResult(
        model_version=model_version,
        artifact_path=artifact_path,
        mae=mae,
        rmse=rmse,
        mape=mape,
        eval_rows=len(eval_rows),
        eval_start_date=eval_start,
        eval_end_date=eval_end,
        mlflow_run_id=run_id,
    )


def _champion_pointer_path() -> str:
    s = get_settings()
    return os.path.join(s.file_storage_path, "models", CHAMPION_FILENAME)


def _write_champion_pointer(artifact_path: str) -> None:
    pointer = _champion_pointer_path()
    os.makedirs(os.path.dirname(pointer), exist_ok=True)
    with open(pointer, "w") as f:
        f.write(artifact_path)
    logger.info("champion pointer written path=%s -> %s", pointer, artifact_path)
