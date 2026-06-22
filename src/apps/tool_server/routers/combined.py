"""
Combined Tool router — mounted at /tools/combined in main.py.
"""

from fastapi import APIRouter

from src.tools.combined_tool.service import answer_forecast_with_regulation_context
from src.tools.schemas import CombinedRequest, CombinedResult, ToolResponse

router = APIRouter()


@router.post(
    "/answer_forecast_with_regulation_context",
    summary="Answer combined forecast and regulation question",
    description=(
        "Answers questions that require both active workforce forecast data and "
        "regulation document context. "
        "Internally calls the Forecast Tool and RAG Tool, combines both contexts, "
        "then sends a single prompt to the LLM Model Endpoint. "
        "The response includes the answer, forecast context used, and regulation citations. "
        "(BRD Section 14.3 — rules.md R15)"
    ),
    response_model=ToolResponse[CombinedResult],
    response_model_exclude_none=False,
)
def combined_endpoint(request: CombinedRequest) -> ToolResponse[CombinedResult]:
    return answer_forecast_with_regulation_context(request)
