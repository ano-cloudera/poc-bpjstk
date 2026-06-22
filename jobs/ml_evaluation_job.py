"""
CAI Job: ML Model Evaluation (SK-ML4)

Evaluates one or more candidate model artifacts on the held-out evaluation
period from ml_feature.workforce_feature_store.

Logs MAE, RMSE, MAPE per candidate to MLflow / CAI Experiments.
Promotes the best candidate (lowest MAE) by writing its path to the
champion pointer file: FILE_STORAGE_PATH/models/champion.txt.

The scoring job reads this pointer to know which model to load.

Schedule: run after ml_training_job.py, before ml_scoring_job.py.
Resource: CPU only (rules.md R8).

Usage (local):
    # Evaluate the single artifact produced by the most recent training run:
    python jobs/ml_evaluation_job.py \
        --artifacts /data/models/forecast-lgbm-20260618120000/model.pkl

    # Evaluate two candidates and promote the best:
    python jobs/ml_evaluation_job.py \
        --artifacts /data/models/forecast-lgbm-20260618120000/model.pkl \
                    /data/models/forecast-baseline-20260618110000/model.pkl

Exit codes:
    0 — success (champion selected and pointer written)
    1 — evaluation data or Impala error
    2 — configuration / argument error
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
JOB_NAME = "ml_evaluation_job"


def main(
    artifact_paths: list[str],
    unit_ids: list[str] | None = None,
    feature_set_version: str = "v1",
    experiment_name: str = "workforce_forecast",
) -> int:
    if not artifact_paths:
        logger.error("job=%s no artifact paths provided", JOB_NAME)
        return 2

    missing = [p for p in artifact_paths if not os.path.exists(p)]
    if missing:
        logger.error("job=%s missing artifacts: %s", JOB_NAME, missing)
        return 2

    from src.ml.evaluate.service import run as evaluate_run

    logger.info(
        "job=%s start candidates=%d units=%s fset_version=%s",
        JOB_NAME, len(artifact_paths), unit_ids, feature_set_version,
    )

    with job_timer() as timer:
        try:
            champion = evaluate_run(
                candidate_artifact_paths=artifact_paths,
                unit_ids=unit_ids,
                feature_set_version=feature_set_version,
                experiment_name=experiment_name,
            )
        except (ImpalaClientError, RuntimeError) as exc:
            log_job_result(
                logger, JOB_NAME, "ERROR",
                input_count=len(artifact_paths), output_count=0,
                duration_seconds=timer["elapsed"], error=exc,
            )
            return 1
        except Exception as exc:
            log_job_result(
                logger, JOB_NAME, "ERROR",
                input_count=len(artifact_paths), output_count=0,
                duration_seconds=timer["elapsed"], error=exc,
            )
            return 1

    logger.info(
        "job=%s champion=%s mae=%.4f rmse=%.4f mape=%.4f%% eval_rows=%d mlflow_run=%s",
        JOB_NAME,
        champion.model_version,
        champion.mae,
        champion.rmse,
        champion.mape * 100,
        champion.eval_rows,
        champion.mlflow_run_id,
    )
    log_job_result(
        logger, JOB_NAME, "SUCCESS",
        input_count=len(artifact_paths),
        output_count=1,
        duration_seconds=timer["elapsed"],
        artifact_path=champion.artifact_path,
    )
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML Model Evaluation Job")
    parser.add_argument(
        "--artifacts", nargs="+", required=True,
        help="One or more absolute paths to pickled model artifact files.",
    )
    parser.add_argument(
        "--units", nargs="*", default=None,
        help="Restrict evaluation to these unit_ids. Default: all units.",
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
            artifact_paths=args.artifacts,
            unit_ids=args.units,
            feature_set_version=args.feature_set_version,
            experiment_name=args.experiment,
        ))
    except Exception as exc:
        logger.error("job=%s fatal_error=%s", JOB_NAME, exc, exc_info=True)
        sys.exit(2)
