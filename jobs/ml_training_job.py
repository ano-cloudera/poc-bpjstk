"""
CAI Job: ML Model Training (SK-ML3)

Reads from ml_feature.workforce_feature_store.
Trains the configured model (lgbm or baseline).
Logs parameters, metrics (MAE, RMSE, MAPE), and artifact to MLflow / CAI Experiments.
Saves pickled model artifact to FILE_STORAGE_PATH/models/<version>/model.pkl.

Schedule: run after ml_transform_job.py.
Resource: CPU only (rules.md R8).

Usage (local):
    python jobs/ml_training_job.py
    python jobs/ml_training_job.py --model lgbm --units OPS001 OPS002
    python jobs/ml_training_job.py --model baseline --experiment workforce_forecast_v2

Environment variables used:
    FILE_STORAGE_PATH     — root path for model artifacts
    MLFLOW_TRACKING_URI   — optional; defaults to local mlruns/ directory

Exit codes:
    0 — success (model trained and artifact saved)
    1 — training data or Impala error
    2 — configuration error
"""

from __future__ import annotations

import argparse
import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.common.logging import get_logger, job_timer, log_job_result
from src.impala.client import ImpalaClientError

logger = get_logger(__name__)
JOB_NAME = "ml_training_job"


def main(
    model_name: str = "lgbm",
    unit_ids: list[str] | None = None,
    feature_set_version: str = "v1",
    experiment_name: str = "workforce_forecast",
) -> int:
    from src.ml.train.service import run as train_run

    logger.info(
        "job=%s start model=%s units=%s fset_version=%s experiment=%s",
        JOB_NAME, model_name, unit_ids, feature_set_version, experiment_name,
    )

    with job_timer() as timer:
        try:
            result = train_run(
                unit_ids=unit_ids,
                feature_set_version=feature_set_version,
                experiment_name=experiment_name,
                model_name=model_name,
            )
        except (ImpalaClientError, RuntimeError) as exc:
            log_job_result(
                logger, JOB_NAME, "ERROR",
                input_count=0, output_count=0,
                duration_seconds=timer["elapsed"], error=exc,
            )
            return 1
        except Exception as exc:
            log_job_result(
                logger, JOB_NAME, "ERROR",
                input_count=0, output_count=0,
                duration_seconds=timer["elapsed"], error=exc,
            )
            return 1

    logger.info(
        "job=%s model_version=%s mae=%.4f rmse=%.4f mape=%.4f%% "
        "train_rows=%d eval_rows=%d mlflow_run=%s",
        JOB_NAME,
        result.model_version,
        result.mae,
        result.rmse,
        result.mape * 100,
        result.train_rows,
        result.eval_rows,
        result.mlflow_run_id,
    )
    log_job_result(
        logger, JOB_NAME, "SUCCESS",
        input_count=result.train_rows + result.eval_rows,
        output_count=1,
        duration_seconds=timer["elapsed"],
        artifact_path=result.artifact_path,
    )
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML Model Training Job")
    parser.add_argument(
        "--model", choices=["lgbm", "baseline"], default="lgbm",
        help="Model variant to train. Default: lgbm.",
    )
    parser.add_argument(
        "--units", nargs="*", default=None,
        help="Space-separated list of unit_ids to train on. Default: all units.",
    )
    parser.add_argument(
        "--feature-set-version", default="v1",
        help="Feature set version to read from feature store. Default: v1.",
    )
    parser.add_argument(
        "--experiment", default="workforce_forecast",
        help="MLflow experiment name. Default: workforce_forecast.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = _parse_args()
        sys.exit(main(
            model_name=args.model,
            unit_ids=args.units,
            feature_set_version=args.feature_set_version,
            experiment_name=args.experiment,
        ))
    except Exception as exc:
        logger.error("job=%s fatal_error=%s", JOB_NAME, exc, exc_info=True)
        sys.exit(2)
