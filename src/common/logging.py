"""
Structured logging setup for all CAI Jobs, Tool Server, and Application components.

Usage:
    from src.common.logging import get_logger
    logger = get_logger(__name__)
    logger.info("Job started", extra={"input_count": 100})

Every job MUST log status, input count, output count, duration, and error details
per rules.md R11. Use log_job_result() as the standard completion log.
"""

import logging
import sys
import time
from contextlib import contextmanager
from typing import Any

from src.config.settings import get_settings


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with the project log level and a consistent format."""
    settings = get_settings()
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(settings.log_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(settings.log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def log_job_result(
    logger: logging.Logger,
    job_name: str,
    status: str,
    input_count: int,
    output_count: int,
    duration_seconds: float,
    artifact_path: str | None = None,
    error: Exception | None = None,
) -> None:
    """
    Emit the standard structured completion log required by rules.md R11.

    Call this at the end of every CAI Job script regardless of success or failure.
    """
    fields: dict[str, Any] = {
        "job": job_name,
        "status": status,
        "input_count": input_count,
        "output_count": output_count,
        "duration_seconds": round(duration_seconds, 3),
    }
    if artifact_path:
        fields["artifact_path"] = artifact_path
    if error:
        fields["error"] = str(error)

    message = (
        f"JOB_RESULT job={job_name} status={status} "
        f"in={input_count} out={output_count} "
        f"duration={fields['duration_seconds']}s"
    )
    if artifact_path:
        message += f" artifact={artifact_path}"
    if error:
        message += f" error={error}"

    if status == "SUCCESS":
        logger.info(message)
    else:
        logger.error(message, exc_info=error)


@contextmanager
def job_timer():
    """Context manager that returns elapsed seconds on exit. Use inside job scripts."""
    start = time.monotonic()
    result = {"elapsed": 0.0}
    try:
        yield result
    finally:
        result["elapsed"] = time.monotonic() - start
