"""
CAI Job: ML Data Preprocessing (SK-ML1)

Reads from ml_raw.operational_timeseries.
Cleans, filters, and aggregates data.
Writes to ml_curated.workforce_daily_agg.

Schedule: run before ml_transform_job.py.
Resource: CPU only (rules.md R8).

Usage (local):
    python jobs/ml_preprocess_job.py
    python jobs/ml_preprocess_job.py --start-date 2025-01-01 --end-date 2025-12-31

Usage (CAI Job):
    Set script path to jobs/ml_preprocess_job.py in the CAI Job config.
    All configuration is read from environment variables.

Exit codes:
    0 — success
    1 — data or Impala error
    2 — configuration error
"""

from __future__ import annotations

import argparse
import sys
import os

# ---------------------------------------------------------------------------
# sys.path bootstrap — makes src.* importable when run as a script from
# the project root, both locally and inside a CAI Job environment.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from datetime import date

from src.common.logging import get_logger, job_timer, log_job_result
from src.impala.client import ImpalaClientError

logger = get_logger(__name__)
JOB_NAME = "ml_preprocess_job"


def main(start_date: date | None = None, end_date: date | None = None) -> int:
    from src.ml.preprocess.service import run as preprocess_run

    logger.info("job=%s start start_date=%s end_date=%s", JOB_NAME, start_date, end_date)

    with job_timer() as timer:
        try:
            input_count, output_count = preprocess_run(start_date, end_date)
        except ImpalaClientError as exc:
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

    log_job_result(
        logger, JOB_NAME, "SUCCESS",
        input_count=input_count, output_count=output_count,
        duration_seconds=timer["elapsed"],
    )
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML Data Preprocessing Job")
    parser.add_argument(
        "--start-date", type=date.fromisoformat, default=None,
        help="Lower bound activity_date (YYYY-MM-DD). Default: all available.",
    )
    parser.add_argument(
        "--end-date", type=date.fromisoformat, default=None,
        help="Upper bound activity_date (YYYY-MM-DD). Default: all available.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = _parse_args()
        sys.exit(main(start_date=args.start_date, end_date=args.end_date))
    except Exception as exc:
        logger.error("job=%s fatal_error=%s", JOB_NAME, exc, exc_info=True)
        sys.exit(2)
