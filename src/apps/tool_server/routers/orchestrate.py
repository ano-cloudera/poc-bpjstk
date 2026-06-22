"""
Orchestrator router — single tool endpoint for Open WebUI.

POST /tools/orchestrate/answer_question

This is the only endpoint that needs to be registered in Open WebUI.
The orchestrator classifies the user's intent and routes internally to
the Forecast, RAG, or Combined tool service.
"""

from fastapi import APIRouter

from src.common.logging import get_logger
from src.tools.orchestrator.schemas import OrchestratorRequest, OrchestratorResponse
from src.tools.orchestrator.service import orchestrate

logger = get_logger(__name__)

router = APIRouter()


@router.post(
    "/answer_question",
    response_model=OrchestratorResponse,
    summary="Answer any BPJSTK question (auto-routed)",
    description=(
        "Single entry point for all BPJSTK AI questions. "
        "The orchestrator classifies the user's intent and routes to the "
        "appropriate tool:\n\n"
        "- **forecast** intent → Forecast Tool (workforce prediction from Impala / ML endpoint)\n"
        "- **regulation** intent → RAG Tool (semantic search over indexed regulation PDFs)\n"
        "- **combined** intent → Combined Tool (forecast + regulation + LLM synthesis)\n"
        "- **unknown** intent → returns a clear out-of-domain message\n\n"
        "Register this endpoint in Open WebUI: "
        "`Admin Panel → Settings → Tools → Add Tool Server` "
        "and point it at `{TOOL_SERVER_BASE_URL}/openapi.json`."
    ),
    tags=["Orchestrator"],
    responses={
        200: {
            "description": "Orchestrator response (check `status` field for outcome)",
            "content": {
                "application/json": {
                    "examples": {
                        "forecast": {
                            "summary": "Forecast intent routed",
                            "value": {
                                "request_id": "orch-a1b2c3",
                                "tool_name": "answer_question",
                                "status": "success",
                                "intent": "forecast",
                                "confidence": 0.95,
                                "result": {
                                    "unit_id": "OPS001",
                                    "forecast_horizon": 7,
                                    "model_version": "v2",
                                    "source": "ml_serving.workforce_forecast_result",
                                    "forecasts": [],
                                },
                                "error_message": None,
                            },
                        },
                        "unknown": {
                            "summary": "Unknown / out-of-domain question",
                            "value": {
                                "request_id": "orch-d4e5f6",
                                "tool_name": "answer_question",
                                "status": "unknown_intent",
                                "intent": "unknown",
                                "confidence": 0.3,
                                "result": None,
                                "error_message": (
                                    "Pertanyaan Anda tidak dapat diklasifikasikan "
                                    "ke dalam domain BPJSTK."
                                ),
                            },
                        },
                    }
                }
            },
        }
    },
)
async def answer_question(request: OrchestratorRequest) -> OrchestratorResponse:
    logger.info(
        "orchestrate question='%s' unit_id=%s horizon=%s",
        request.question[:80], request.unit_id, request.forecast_horizon,
    )
    return orchestrate(request)
