"""
CAI Job: ML Scoring and Publishing (SK-ML5)

Loads the champion model artifact (or a specified artifact), generates
walk-forward forecasts for all configured units, and writes results to
ml_serving.workforce_forecast_result.

This job populates the Impala cache that the Forecast Tool (R14) reads first.
After a successful scoring run, the Forecast Tool will serve these pre-computed
results without calling the ML endpoint.

Schedule: run after ml_evaluation_job.py; re-run periodically (e.g., weekly)
to refresh the forecast cache with new predictions.
Resource: CPU only (rules.md R8).

Usage (local):
    python jobs/ml_scoring_job.py
    python jobs/ml_scoring_job.py --units OPS001 OPS002 --horizon 14
    python jobs/ml_scoring_job.py --artifact /data/models/forecast-lgbm-20260618/model.pkl

Exit codes:
    0 — success
    1 — scoring or Impala error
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
JOB_NAME = "ml_scoring_job"


def main(
    unit_ids: list[str] | None = None,
    forecast_horizon: int = 30,
    artifact_path: str | None = None,
) -> int:
    from src.ml.score.service import run as score_run

    logger.info(
        "job=%s start units=%s horizon=%d artifact=%s",
        JOB_NAME, unit_ids, forecast_horizon, artifact_path or "champion",
    )

    with job_timer() as timer:
        try:
            unit_count, rows_written, model_version = score_run(
                unit_ids=unit_ids,
                forecast_horizon=forecast_horizon,
                artifact_path_override=artifact_path,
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
        "job=%s model_version=%s units=%d forecast_rows=%d",
        JOB_NAME, model_version, unit_count, rows_written,
    )
    log_job_result(
        logger, JOB_NAME, "SUCCESS",
        input_count=unit_count,
        output_count=rows_written,
        duration_seconds=timer["elapsed"],
    )
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML Scoring and Publishing Job")
    parser.add_argument(
        "--units", nargs="*", default=None,
        help="Unit IDs to score. Default: all units in feature store.",
    )
    parser.add_argument(
        "--horizon", type=int, default=30,
        help="Forecast horizon in days. Default: 30.",
    )
    parser.add_argument(
        "--artifact", default=None,
        help=(
            "Absolute path to a specific model artifact (.pkl). "
            "Default: reads champion pointer from FILE_STORAGE_PATH/models/champion.txt."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = _parse_args()
        sys.exit(main(
            unit_ids=args.units,
            forecast_horizon=args.horizon,
            artifact_path=args.artifact,
        ))
    except Exception as exc:
        logger.error("job=%s fatal_error=%s", JOB_NAME, exc, exc_info=True)
        sys.exit(2)
