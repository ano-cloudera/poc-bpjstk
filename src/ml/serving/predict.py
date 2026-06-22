"""
CAI Model Deployment — Prediction Endpoint (SK-ML6)

FastAPI application that serves the ML Forecasting Model Deployment REST API.

API contract (BRD Section 8.4.1 — extended with per-day forecasts array):

  POST /predict
  Body:
    {
      "unit_id":          "OPS001",
      "start_date":       "2026-07-01",    # first forecast date (inclusive)
      "forecast_horizon": 30               # number of days to forecast
    }

  Response 200:
    {
      "unit_id":                  "OPS001",
      "start_date":               "2026-07-01",
      "forecast_horizon":         30,
      "forecasts": [
        {
          "forecast_date":              "2026-07-01",
          "predicted_active_workforce": 1234.5,
          "lower_bound":                1111.1,
          "upper_bound":                1358.0
        },
        ...
      ],
      "model_version": "forecast-lgbm-20260618120000",
      "request_id":    "pred-a1b2c3d4e5f6"
    }

  Response 422: validation error (missing/invalid fields)
  Response 503: model not loaded (startup failed)
  Response 500: unexpected prediction error

  GET /health
    {"status": "ok"|"degraded", "model_version": "...", "model_ready": true|false}

  POST /reload   (admin — no auth for PoC)
    Reloads the champion artifact in-place without restarting the process.
    {"reloaded": true|false, "model_version": "..."}

Running locally:
  uvicorn src.ml.serving.predict:app --host 0.0.0.0 --port 8080 --reload

In CAI Model Deployment:
  Set the entrypoint to src/ml/serving/predict.py and expose port 8080.
  Set FILE_STORAGE_PATH (and optionally MODEL_ARTIFACT_PATH) as project
  environment variables.
"""

from __future__ import annotations

import math
import os
from datetime import date, timedelta
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from src.common.logging import get_logger
from src.common.request_id import generate_prefixed
from src.ml.serving import model as model_store
from src.ml.train.service import FEATURE_COLS, predict

logger = get_logger(__name__)

_YEAR_DAYS = 365.25
_2PI = 2.0 * math.pi
_ID_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1), (5, 1), (8, 17), (12, 25), (12, 26),
}

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    unit_id: str = Field(
        ...,
        min_length=1,
        description="Operational unit identifier.",
        examples=["OPS001"],
    )
    start_date: date = Field(
        ...,
        description="First forecast date (inclusive). Must not be in the past.",
        examples=["2026-07-01"],
    )
    forecast_horizon: int = Field(
        ...,
        ge=1,
        le=90,
        description="Number of calendar days to forecast from start_date.",
        examples=[30],
    )

    @field_validator("unit_id")
    @classmethod
    def unit_id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("unit_id must not be blank or whitespace.")
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "unit_id": "OPS001",
                    "start_date": "2026-07-01",
                    "forecast_horizon": 30,
                }
            ]
        }
    }


class ForecastDay(BaseModel):
    forecast_date: str
    predicted_active_workforce: float
    lower_bound: float
    upper_bound: float


class PredictResponse(BaseModel):
    unit_id: str
    start_date: str
    forecast_horizon: int
    forecasts: list[ForecastDay]
    model_version: str
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_ready: bool
    artifact_path: str


class ReloadResponse(BaseModel):
    reloaded: bool
    model_version: str


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="BPJSTK ML Forecasting Endpoint",
    description=(
        "CAI Model Deployment — Active Workforce Forecasting Service. "
        "Accepts unit_id, start_date, and forecast_horizon; "
        "returns a per-day forecast array with confidence bounds. "
        "(BRD Section 8.4.1 — SK-ML6)"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Model readiness check",
    tags=["Operations"],
)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if model_store.is_ready() else "degraded",
        model_version=model_store.get_model_version(),
        model_ready=model_store.is_ready(),
        artifact_path=model_store.get_artifact_path(),
    )


@app.post(
    "/reload",
    response_model=ReloadResponse,
    summary="Reload champion model artifact in-place",
    tags=["Operations"],
)
def reload() -> ReloadResponse:
    """
    Re-read the champion pointer and swap the in-memory model.
    Use after running ml_evaluation_job.py to promote a new champion without
    restarting the deployment.
    """
    success = model_store.reload()
    return ReloadResponse(
        reloaded=success,
        model_version=model_store.get_model_version(),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Generate workforce forecast",
    tags=["Forecast"],
)
def predict_endpoint(request: PredictRequest) -> PredictResponse:
    """
    Generate a walk-forward active workforce forecast.

    The model seeds from the last available feature row in
    ml_feature.workforce_feature_store for the given unit_id, then
    walks forward day-by-day, updating lag and rolling features at each step
    so that each prediction feeds into the next.

    Returns per-day predictions from start_date through
    start_date + forecast_horizon - 1.
    """
    request_id = generate_prefixed("pred")

    logger.info(
        "predict request_id=%s unit_id=%s start_date=%s horizon=%d",
        request_id, request.unit_id, request.start_date, request.forecast_horizon,
    )

    if not model_store.is_ready():
        logger.error("predict model_not_ready request_id=%s", request_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "model_not_loaded",
                "message": (
                    "The forecasting model failed to load at startup. "
                    "Check FILE_STORAGE_PATH and MODEL_ARTIFACT_PATH settings, "
                    "then restart the deployment or call POST /reload."
                ),
                "request_id": request_id,
            },
        )

    loaded_model = model_store.get_model()
    model_version = model_store.get_model_version()
    model_name = "lgbm" if "lgbm" in model_version else "baseline"

    try:
        seed = _get_seed_row(request.unit_id)
    except Exception as exc:
        logger.error(
            "predict seed_read_failed request_id=%s unit_id=%s error=%s",
            request_id, request.unit_id, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "seed_read_error",
                "message": f"Failed to read feature data for unit '{request.unit_id}': {exc}",
                "request_id": request_id,
            },
        )

    if seed is None:
        logger.warning(
            "predict no_seed_row request_id=%s unit_id=%s",
            request_id, request.unit_id,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "unit_not_found",
                "message": (
                    f"No feature data found for unit_id '{request.unit_id}' "
                    "in ml_feature.workforce_feature_store. "
                    "Ensure the unit has been preprocessed and transformed."
                ),
                "request_id": request_id,
            },
        )

    try:
        forecast_days = _walk_forward(
            model=loaded_model,
            model_name=model_name,
            seed=seed,
            start_date=request.start_date,
            horizon=request.forecast_horizon,
        )
    except Exception as exc:
        logger.error(
            "predict inference_failed request_id=%s unit_id=%s error=%s",
            request_id, request.unit_id, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "inference_error",
                "message": f"Forecast generation failed: {exc}",
                "request_id": request_id,
            },
        )

    logger.info(
        "predict ok request_id=%s unit_id=%s days=%d version=%s",
        request_id, request.unit_id, len(forecast_days), model_version,
    )

    return PredictResponse(
        unit_id=request.unit_id,
        start_date=str(request.start_date),
        forecast_horizon=request.forecast_horizon,
        forecasts=forecast_days,
        model_version=model_version,
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# Forecast engine
# ---------------------------------------------------------------------------

def _walk_forward(
    model: Any,
    model_name: str,
    seed: dict[str, Any],
    start_date: date,
    horizon: int,
) -> list[ForecastDay]:
    """
    Walk-forward forecast starting from a seed feature row.

    The seed is the most recent known feature row for the unit (from Impala).
    We walk one step past the seed date until we reach start_date, then
    collect horizon days of output.

    If start_date is after the seed date, we silently walk forward without
    collecting output until we reach start_date, then collect horizon days.
    If start_date is at or before the seed date, we begin collecting from
    seed_date + 1 day and return horizon days starting from there.
    """
    from src.ml.train.service import TARGET_COL

    history: list[float] = [
        float(seed.get("lag_14") or seed.get("rolling_mean_7") or 0.0),
        float(seed.get("lag_7")  or seed.get("rolling_mean_7") or 0.0),
        float(seed.get("lag_1")  or seed.get("rolling_mean_7") or 0.0),
        float(seed.get(TARGET_COL) or seed.get("rolling_mean_7") or 0.0),
    ]
    while len(history) < 30:
        history.insert(0, history[0])

    seed_date = _parse_date(seed["activity_date"])
    first_day = seed_date.toordinal() - int(float(seed.get("trend") or 0))

    results: list[ForecastDay] = []

    # Walk from the day after seed_date.
    # We always need to walk at least to start_date, then collect horizon days.
    walk_end = max(
        (start_date + timedelta(days=horizon - 1)).toordinal(),
        (seed_date + timedelta(days=horizon)).toordinal(),
    )
    current = seed_date + timedelta(days=1)

    while current.toordinal() <= walk_end:
        d = current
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

        value = max(0.0, predict(model, model_name, feature_row))
        history.append(value)

        if d >= start_date and len(results) < horizon:
            results.append(ForecastDay(
                forecast_date=str(d),
                predicted_active_workforce=round(value, 4),
                lower_bound=round(max(0.0, value * 0.90), 4),
                upper_bound=round(value * 1.10, 4),
            ))

        current += timedelta(days=1)

    return results


def _get_seed_row(unit_id: str) -> dict[str, Any] | None:
    """
    Fetch the most recent feature row for unit_id from Impala.

    Importing inside the function so the module can be imported in
    environments where Impala is not configured (e.g., unit tests that
    mock at the predict level rather than at the Impala level).
    """
    from src.impala.client import execute_query
    from src.ml.train.service import TARGET_COL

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


def _parse_date(val: Any) -> date:
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
