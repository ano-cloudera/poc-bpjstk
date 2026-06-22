"""
CAI Model Deployment — Model Loader (SK-ML6)

This module is the model lifecycle layer for the CAI Model Deployment process.
It owns a single module-level loaded model so the artifact is read from disk
exactly once when the deployment container starts, then reused across all
predict() calls for the lifetime of the process.

Responsibilities:
  - Read the champion artifact path from FILE_STORAGE_PATH/models/champion.txt
    (written by ml_evaluation_job.py), or accept an explicit override via the
    MODEL_ARTIFACT_PATH environment variable.
  - Load the pickled artifact into memory at import time.
  - Expose model(), model_version(), and reload() for use by predict.py.

Environment variables:
  FILE_STORAGE_PATH    — root of file storage; champion.txt lives under
                         $FILE_STORAGE_PATH/models/champion.txt
  MODEL_ARTIFACT_PATH  — optional override; if set, bypasses the champion
                         pointer and loads the given .pkl file directly.
                         Useful for blue/green deployments or canary runs.
  LOG_LEVEL            — controls logging verbosity (inherited from settings)

CAI deployment note:
  In CAI Model Deployment, set FILE_STORAGE_PATH (and optionally
  MODEL_ARTIFACT_PATH) as Project Environment Variables. The deployment
  reads them at startup. No code change is needed to swap model versions —
  update MODEL_ARTIFACT_PATH and restart the deployment.
"""

from __future__ import annotations

import os
import pickle
from typing import Any

from src.common.logging import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level state — initialised once at import time
# ---------------------------------------------------------------------------

_model: Any = None
_model_version: str = "unknown"
_artifact_path: str = ""


def _resolve_artifact_path() -> str:
    """
    Determine which artifact to load, in priority order:
      1. MODEL_ARTIFACT_PATH env var (explicit override)
      2. Champion pointer file at FILE_STORAGE_PATH/models/champion.txt
    """
    explicit = os.environ.get("MODEL_ARTIFACT_PATH", "").strip()
    if explicit:
        return explicit

    s = get_settings()
    champion_ptr = os.path.join(s.file_storage_path, "models", "champion.txt")
    if not os.path.exists(champion_ptr):
        raise FileNotFoundError(
            f"Champion pointer not found at '{champion_ptr}'. "
            "Run ml_evaluation_job.py to promote a champion model, "
            "or set MODEL_ARTIFACT_PATH to an explicit artifact path."
        )
    with open(champion_ptr) as f:
        path = f.read().strip()
    if not path:
        raise ValueError(
            f"Champion pointer '{champion_ptr}' is empty. "
            "Re-run ml_evaluation_job.py to write a valid artifact path."
        )
    return path


def _version_from_path(artifact_path: str) -> str:
    """
    Infer the model version string from the artifact directory name.

    Expected structure: .../models/<version>/model.pkl
    Falls back to the directory name if the structure doesn't match.
    """
    return os.path.basename(os.path.dirname(artifact_path)) or "unknown"


def _load(artifact_path: str) -> Any:
    if not os.path.exists(artifact_path):
        raise FileNotFoundError(
            f"Model artifact not found at '{artifact_path}'. "
            "Ensure the training and evaluation jobs have completed "
            "and FILE_STORAGE_PATH is mounted correctly."
        )
    with open(artifact_path, "rb") as f:
        loaded = pickle.load(f)
    return loaded


def _initialize() -> None:
    """Load the artifact into module-level state. Called once at import time."""
    global _model, _model_version, _artifact_path

    try:
        _artifact_path = _resolve_artifact_path()
        _model = _load(_artifact_path)
        _model_version = _version_from_path(_artifact_path)
        logger.info(
            "model_loaded artifact=%s version=%s",
            _artifact_path, _model_version,
        )
    except (FileNotFoundError, ValueError) as exc:
        # Log but do not raise — predict.py will return a clear error response
        # rather than crashing the deployment process at startup.
        logger.error("model_load_failed error=%s", exc)
        _model = None
        _model_version = "unloaded"
        _artifact_path = ""


# Run at import time so the model is ready before the first request arrives.
_initialize()


# ---------------------------------------------------------------------------
# Public API used by predict.py
# ---------------------------------------------------------------------------

def get_model() -> Any:
    """Return the loaded model object. None if loading failed."""
    return _model


def get_model_version() -> str:
    """Return the version string inferred from the artifact path."""
    return _model_version


def get_artifact_path() -> str:
    """Return the path that was loaded (empty string if loading failed)."""
    return _artifact_path


def is_ready() -> bool:
    """True if the model loaded successfully and is ready to serve predictions."""
    return _model is not None


def reload() -> bool:
    """
    Re-resolve the champion pointer and reload the artifact in-place.

    Returns True on success, False on failure (old model remains active).
    Used by the /reload admin endpoint (predict.py) to pick up a new champion
    without restarting the deployment process.
    """
    global _model, _model_version, _artifact_path

    try:
        new_path = _resolve_artifact_path()
        new_model = _load(new_path)
        new_version = _version_from_path(new_path)

        _artifact_path = new_path
        _model = new_model
        _model_version = new_version

        logger.info("model_reloaded artifact=%s version=%s", new_path, new_version)
        return True
    except Exception as exc:
        logger.error("model_reload_failed error=%s", exc)
        return False
