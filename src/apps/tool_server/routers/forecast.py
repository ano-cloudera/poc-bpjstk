"""
Forecast Tool router — mounted at /tools/forecast in main.py.
"""

from fastapi import APIRouter

from src.tools.forecast_tool.service import get_forecast_result
from src.tools.schemas import ForecastRequest, ForecastResult, ToolResponse

router = APIRouter()


@router.post(
    "/get_forecast_result",
    summary="Get workforce forecast result",
    description=(
        "Retrieves active workforce forecast for the given operational unit and date range. "
        "Returns cached results from Impala when available; "
        "calls the ML Forecasting Model Endpoint for fresh predictions otherwise. "
        "(BRD Section 14.1 — rules.md R14)"
    ),
    response_model=ToolResponse[ForecastResult],
    response_model_exclude_none=False,
)
def forecast_endpoint(request: ForecastRequest) -> ToolResponse[ForecastResult]:
    return get_forecast_result(request)
