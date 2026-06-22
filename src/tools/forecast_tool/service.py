"""
Forecast Tool service layer.

Implements get_forecast_result per BRD Section 14.1 and rules.md R14.

Priority logic (rules.md R14):
  1. Query Impala ml_serving.workforce_forecast_result for cached results,
     unless force_refresh=True is set in the request.
  2. Only call the ML endpoint if no cached rows exist for the requested period.
  3. Write an audit row to rag_meta.tool_call_audit (rules.md R16).
     The audit write is best-effort — an Impala error there must not fail the
     tool response.

ML endpoint contract (BRD Section 8.4.1):
  POST {ML_FORECAST_ENDPOINT_URL}
  Body:  {"unit_id": str, "start_date": "YYYY-MM-DD", "forecast_horizon": int}
  Reply: {
    "unit_id": str,
    "forecast_horizon": int,
    "forecasts": [
      {"forecast_date": "YYYY-MM-DD", "predicted_active_workforce": float,
       "lower_bound": float | null, "upper_bound": float | null}
    ],
    "model_version": str,
    "request_id": str
  }

  If the endpoint returns a flat single-value response (older contract):
  {"unit_id": str, "forecast_horizon": int,
   "predicted_active_workforce": float, "model_version": str, "request_id": str}
  the service expands it into per-day rows using _date_range().
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

import httpx

from src.common.logging import get_logger
from src.common.request_id import generate_prefixed
from src.config.settings import get_settings
from src.impala.client import ImpalaClientError
from src.impala.repository import get_forecast_by_unit_and_period, insert_tool_call_audit
from src.tools.schemas import (
    ForecastRequest,
    ForecastResult,
    ForecastResultItem,
    ToolResponse,
)

logger = get_logger(__name__)

TOOL_NAME = "get_forecast_result"

# Timeout for ML endpoint calls in seconds
_ML_ENDPOINT_TIMEOUT = 30.0


def get_forecast_result(request: ForecastRequest) -> ToolResponse[ForecastResult]:
    """
    Retrieve workforce forecast for a unit over a date range.

    Tries the Impala cache first (unless force_refresh=True); falls back to
    the ML endpoint for fresh predictions when the cache has no matching rows
    (rules.md R14).
    """
    request_id = generate_prefixed("forecast")
    start_time = time.monotonic()

    logger.info(
        "tool=%s request_id=%s unit_id=%s start=%s end=%s horizon=%d force_refresh=%s",
        TOOL_NAME, request_id, request.unit_id,
        request.start_date, request.end_date, request.forecast_horizon, request.force_refresh,
    )

    try:
        cached_rows: list[dict[str, Any]] = []

        if not request.force_refresh:
            cached_rows = _fetch_from_impala(
                request.unit_id, request.start_date, request.end_date
            )

        if cached_rows:
            source = "ml_serving.workforce_forecast_result"
            model_version = str(cached_rows[0].get("model_version", "unknown"))
            forecasts = [
                ForecastResultItem(
                    forecast_date=str(r["forecast_date"]),
                    predicted_active_workforce=float(r["predicted_active_workforce"]),
                    lower_bound=float(r["lower_bound"]) if r.get("lower_bound") is not None else None,
                    upper_bound=float(r["upper_bound"]) if r.get("upper_bound") is not None else None,
                )
                for r in cached_rows
            ]
            logger.info(
                "tool=%s request_id=%s source=impala_cache rows=%d",
                TOOL_NAME, request_id, len(forecasts),
            )
        else:
            log_reason = "force_refresh=True" if request.force_refresh else "cache_miss"
            logger.info(
                "tool=%s request_id=%s %s calling_ml_endpoint",
                TOOL_NAME, request_id, log_reason,
            )
            endpoint_response = _fetch_from_ml_endpoint(
                request.unit_id, request.start_date, request.forecast_horizon
            )
            source = "ml_endpoint"
            model_version = str(endpoint_response.get("model_version", "unknown"))

            if "forecasts" in endpoint_response and isinstance(endpoint_response["forecasts"], list):
                forecasts = [
                    ForecastResultItem(
                        forecast_date=str(f["forecast_date"]),
                        predicted_active_workforce=float(f["predicted_active_workforce"]),
                        lower_bound=float(f["lower_bound"]) if f.get("lower_bound") is not None else None,
                        upper_bound=float(f["upper_bound"]) if f.get("upper_bound") is not None else None,
                    )
                    for f in endpoint_response["forecasts"]
                ]
            else:
                # Flat single-value response — expand into per-day rows
                flat_value = float(endpoint_response.get("predicted_active_workforce", 0.0))
                forecasts = [
                    ForecastResultItem(
                        forecast_date=str(d),
                        predicted_active_workforce=flat_value,
                        lower_bound=None,
                        upper_bound=None,
                    )
                    for d in _date_range(request.start_date, request.forecast_horizon)
                ]

            logger.info(
                "tool=%s request_id=%s source=ml_endpoint rows=%d model=%s",
                TOOL_NAME, request_id, len(forecasts), model_version,
            )

        result = ForecastResult(
            unit_id=request.unit_id,
            forecast_horizon=request.forecast_horizon,
            model_version=model_version,
            source=source,
            forecasts=forecasts,
        )

        _write_audit(
            request_id=request_id,
            question=f"Forecast for {request.unit_id} {request.start_date} to {request.end_date}",
            status="SUCCESS",
            response_time_ms=int((time.monotonic() - start_time) * 1000),
        )

        return ToolResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status="success",
            result=result,
        )

    except (ImpalaClientError, httpx.HTTPError, httpx.TimeoutException) as exc:
        response_ms = int((time.monotonic() - start_time) * 1000)
        logger.error("tool=%s request_id=%s error=%s", TOOL_NAME, request_id, exc, exc_info=True)
        _write_audit(
            request_id=request_id,
            question=f"Forecast for {request.unit_id}",
            status="ERROR",
            response_time_ms=response_ms,
        )
        return ToolResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status="error",
            error_message=str(exc),
        )
    except Exception as exc:
        response_ms = int((time.monotonic() - start_time) * 1000)
        logger.error("tool=%s request_id=%s unexpected error=%s", TOOL_NAME, request_id, exc, exc_info=True)
        _write_audit(
            request_id=request_id,
            question=f"Forecast for {request.unit_id}",
            status="ERROR",
            response_time_ms=response_ms,
        )
        return ToolResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status="error",
            error_message=f"Unexpected error: {exc}",
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _fetch_from_impala(
    unit_id: str,
    start_date: date,
    end_date: date,
) -> list[dict[str, Any]]:
    """
    Query Impala cache for forecast rows matching the requested unit and date range.

    Raises ImpalaClientError on connection or query failure — caller handles it.
    """
    logger.debug("impala_cache_lookup unit_id=%s start=%s end=%s", unit_id, start_date, end_date)
    return get_forecast_by_unit_and_period(unit_id, start_date, end_date)


def _fetch_from_ml_endpoint(
    unit_id: str,
    start_date: date,
    forecast_horizon: int,
) -> dict[str, Any]:
    """
    Call the ML Model Deployment endpoint for a fresh forecast prediction.

    Input/output contract from BRD Section 8.4.1.

    Raises httpx.HTTPError or httpx.TimeoutException on network/HTTP failure.
    Raises ValueError if the response is not valid JSON or missing required keys.
    """
    s = get_settings()
    if not s.ml_forecast_endpoint_url:
        raise ValueError(
            "ML_FORECAST_ENDPOINT_URL is not configured. "
            "Set this environment variable to enable fresh predictions."
        )

    url = s.ml_forecast_endpoint_url
    payload = {
        "unit_id": unit_id,
        "start_date": str(start_date),
        "forecast_horizon": forecast_horizon,
    }
    headers = {"Content-Type": "application/json"}
    if s.ml_forecast_endpoint_api_key:
        headers["Authorization"] = f"Bearer {s.ml_forecast_endpoint_api_key}"

    logger.debug("ml_endpoint_call url=%s unit_id=%s horizon=%d", url, unit_id, forecast_horizon)

    with httpx.Client(timeout=_ML_ENDPOINT_TIMEOUT) as client:
        response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()

    data: dict[str, Any] = response.json()
    if "unit_id" not in data:
        raise ValueError(
            f"ML endpoint response missing required 'unit_id' key. Got keys: {list(data.keys())}"
        )
    return data


def _write_audit(request_id: str, question: str, status: str, response_time_ms: int) -> None:
    """
    Write a tool call audit row to rag_meta.tool_call_audit (rules.md R16).

    This is best-effort: if Impala is unavailable, we log the error and continue.
    An audit failure must never fail the tool response.
    """
    try:
        insert_tool_call_audit(
            request_id=request_id,
            user_id="anonymous",
            tool_name=TOOL_NAME,
            question=question,
            status=status,
            response_time_ms=response_time_ms,
        )
    except Exception as audit_exc:
        logger.warning(
            "audit_write_failed request_id=%s error=%s (non-fatal)",
            request_id, audit_exc,
        )


def _date_range(start: date, horizon: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(horizon)]
