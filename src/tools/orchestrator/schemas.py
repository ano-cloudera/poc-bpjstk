"""
Pydantic schemas for the Orchestrator tool.

These are separate from src/tools/schemas.py because the orchestrator
wraps the other tools' result types dynamically — the result field is
intentionally Any to accommodate all three tool payloads.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class OrchestratorRequest(BaseModel):
    """
    Input for the single orchestrator endpoint (POST /tools/orchestrate).

    The caller only needs to provide a natural language question.
    unit_id and forecast_horizon are optional hints — the orchestrator
    extracts them from the question via the classifier when not provided.
    """

    question: str = Field(
        ...,
        min_length=3,
        description="Natural language question from the user.",
        examples=[
            "Berapa kebutuhan tenaga kerja unit OPS001 minggu depan?",
            "Apa aturan terkait perhitungan JHT untuk karyawan kontrak?",
            "Bagaimana kondisi SDM unit 101 dibandingkan regulasi yang berlaku?",
        ],
    )
    unit_id: str | None = Field(
        default=None,
        description=(
            "Operational unit identifier. Optional — extracted from question by the classifier "
            "when not provided. Provide explicitly for more reliable routing."
        ),
        examples=["OPS001"],
    )
    forecast_horizon: int | None = Field(
        default=None,
        ge=1,
        le=90,
        description="Forecast horizon in days. Defaults to 7 when not provided.",
        examples=[7],
    )
    top_k: int | None = Field(
        default=5,
        ge=1,
        le=20,
        description="Max regulation chunks to retrieve (regulation and combined intents).",
        examples=[5],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "Berapa kebutuhan tenaga kerja unit OPS001 minggu depan?",
                    "unit_id": "OPS001",
                },
                {
                    "question": "Apa aturan pesangon untuk karyawan yang di-PHK?",
                },
                {
                    "question": "Bagaimana kondisi SDM unit 101 sesuai regulasi JHT yang berlaku?",
                    "unit_id": "101",
                    "forecast_horizon": 14,
                },
            ]
        }
    }


class IntentClassification(BaseModel):
    """Internal model — result of LLM or keyword intent classification."""

    intent: str = Field(
        ...,
        description="Classified intent: forecast | regulation | combined | unknown",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Classifier confidence score.",
    )
    reason: str = Field(
        default="",
        description="One-sentence explanation from the classifier.",
    )
    unit_id: str | None = Field(
        default=None,
        description="unit_id extracted from the question by the classifier, if any.",
    )
    forecast_horizon: int | None = Field(
        default=None,
        description="forecast_horizon extracted from the question by the classifier, if any.",
    )


class OrchestratorResponse(BaseModel):
    """
    Unified response envelope returned by POST /tools/orchestrate.

    The result field contains the payload from whichever tool was routed to:
      - ForecastResult      when intent == "forecast"
      - RAGResult           when intent == "regulation"
      - CombinedResult      when intent == "combined"
      - None                when intent == "unknown" or status == "error"

    The intent and confidence fields let the caller (or Open WebUI) understand
    which tool was invoked and how confident the classifier was.
    """

    request_id: str = Field(
        ...,
        description="UUID identifying this orchestrator call. Written to rag_meta.tool_call_audit.",
    )
    tool_name: str = Field(
        default="answer_question",
        description="Always 'answer_question' — the single tool registered in Open WebUI.",
    )
    status: str = Field(
        ...,
        description=(
            "'success'        — tool executed and returned a result. "
            "'partial'        — Combined Tool succeeded but regulation context was absent. "
            "'no_context_found' — RAG Tool found no matching chunks. "
            "'unknown_intent' — question could not be classified into a supported domain. "
            "'blocked'        — guardrails blocked the question; error_message has the reason. "
            "'error'          — unexpected failure; error_message is set."
        ),
    )
    intent: str = Field(
        ...,
        description="Classified intent: forecast | regulation | combined | unknown | error",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Classifier confidence score (0.0–1.0).",
    )
    result: Any = Field(
        default=None,
        description=(
            "Tool-specific result payload. Type depends on intent: "
            "ForecastResult | RAGResult | CombinedResult | None."
        ),
    )
    error_message: str | None = Field(
        default=None,
        description="Human-readable error. Null when status is 'success' or 'partial'.",
    )
