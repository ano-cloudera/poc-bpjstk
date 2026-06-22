"""
Shared Pydantic request and response schemas for all three tools.

These schemas are the contract between Open WebUI (or any caller) and the
Tool Server. They map exactly to the BRD Section 14 tool specifications.

Every response envelope carries:
  request_id   — UUID generated at the start of the tool call (rules.md R16)
  tool_name    — the canonical tool function name
  status       — "success" | "error"
  result       — tool-specific payload (None when status == "error")
  error_message — human-readable error string (None when status == "success")

Tool-specific payloads are defined as separate models and nested into
ToolResponse.result so OpenAPI renders distinct schemas per endpoint.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Generic response envelope
# ---------------------------------------------------------------------------

ResultT = TypeVar("ResultT")


class ToolResponse(BaseModel, Generic[ResultT]):
    """Standard envelope returned by every tool endpoint."""

    request_id: str = Field(
        ...,
        description="UUID identifying this tool call. Written to rag_meta.tool_call_audit.",
        examples=["a1b2c3d4-e5f6-7890-abcd-ef1234567890"],
    )
    tool_name: str = Field(
        ...,
        description="Canonical name of the tool that handled this request.",
        examples=["get_forecast_result"],
    )
    status: str = Field(
        ...,
        description=(
            "Outcome of the tool call. "
            "'success' — result is populated and complete. "
            "'no_context_found' — RAG Tool found zero matching chunks; result.answer is null. "
            "'partial' — Combined Tool succeeded but regulation context was absent; "
            "answer is forecast-only. "
            "'error' — unexpected failure; result is null, error_message is set."
        ),
        examples=["success"],
    )
    result: ResultT | None = Field(
        default=None,
        description="Tool-specific result payload. Null when status is 'error'.",
    )
    error_message: str | None = Field(
        default=None,
        description="Human-readable error description. Null when status is 'success'.",
    )


# ---------------------------------------------------------------------------
# Forecast Tool  (BRD Section 14.1)
# ---------------------------------------------------------------------------

class ForecastRequest(BaseModel):
    """Input for get_forecast_result."""

    unit_id: str = Field(
        ...,
        description="Operational unit identifier to forecast for.",
        examples=["OPS001"],
    )
    start_date: date = Field(
        ...,
        description="Start date of the requested forecast window (inclusive).",
        examples=["2026-07-01"],
    )
    end_date: date = Field(
        ...,
        description="End date of the requested forecast window (inclusive).",
        examples=["2026-07-07"],
    )
    forecast_horizon: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Horizon in days. Used when calling the ML endpoint for fresh predictions.",
        examples=[7],
    )

    force_refresh: bool = Field(
        default=False,
        description=(
            "When True, skip the Impala cache and always call the ML endpoint "
            "for a fresh prediction. Useful for on-demand re-scoring."
        ),
    )

    model_config = {"json_schema_extra": {"examples": [
        {
            "unit_id": "OPS001",
            "start_date": "2026-07-01",
            "end_date": "2026-07-07",
            "forecast_horizon": 7,
            "force_refresh": False,
        }
    ]}}


class ForecastResultItem(BaseModel):
    """One forecast row for a single date."""

    forecast_date: str = Field(..., description="Date being forecast (YYYY-MM-DD).")
    predicted_active_workforce: float = Field(..., description="Predicted active workforce headcount.")
    lower_bound: float | None = Field(default=None, description="Lower confidence bound.")
    upper_bound: float | None = Field(default=None, description="Upper confidence bound.")


class ForecastResult(BaseModel):
    """Payload returned inside ToolResponse.result for the Forecast Tool."""

    unit_id: str
    forecast_horizon: int
    model_version: str = Field(..., description="Model artifact version that produced these forecasts.")
    source: str = Field(
        ...,
        description=(
            "'ml_serving.workforce_forecast_result' when served from Impala cache; "
            "'ml_endpoint' when freshly computed by the ML Model Deployment."
        ),
    )
    forecasts: list[ForecastResultItem]


# ---------------------------------------------------------------------------
# RAG Tool  (BRD Section 14.2)
# ---------------------------------------------------------------------------

class RAGRequest(BaseModel):
    """Input for search_regulation."""

    query: str = Field(
        ...,
        min_length=3,
        description="Natural language query to search against indexed regulation documents.",
        examples=["aturan penyesuaian tim operasional saat demand meningkat"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of document chunks to retrieve.",
        examples=[5],
    )
    category: str | None = Field(
        default=None,
        description="Optional Qdrant payload filter to restrict search to a document category.",
        examples=["operasional"],
    )

    model_config = {"json_schema_extra": {"examples": [
        {
            "query": "aturan penyesuaian tim operasional saat demand meningkat",
            "top_k": 5,
        }
    ]}}


class RegulationChunk(BaseModel):
    """A single retrieved document chunk with citation metadata."""

    chunk_id: str
    document_name: str = Field(..., description="Original PDF filename.")
    page_number: int = Field(..., description="Source page number (1-indexed).")
    section_name: str | None = Field(default=None, description="Section heading if detected.")
    text: str = Field(..., description="Chunk text content.")
    score: float | None = Field(default=None, description="Semantic similarity score from Qdrant.")


class RAGResult(BaseModel):
    """Payload returned inside ToolResponse.result for the RAG Tool."""

    query: str
    chunks: list[RegulationChunk]
    answer: str | None = Field(
        default=None,
        description=(
            "LLM-generated answer grounded in retrieved chunks. "
            "Null if no chunks were found — caller must treat this as 'context not available'."
        ),
    )


# ---------------------------------------------------------------------------
# Combined Tool  (BRD Section 14.3)
# ---------------------------------------------------------------------------

class CombinedRequest(BaseModel):
    """Input for answer_forecast_with_regulation_context."""

    unit_id: str = Field(
        ...,
        description="Operational unit to retrieve forecast for.",
        examples=["OPS001"],
    )
    forecast_horizon: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Forecast horizon in days.",
        examples=[7],
    )
    question: str = Field(
        ...,
        min_length=5,
        description="Combined natural language question referencing both forecast and regulation context.",
        examples=["Kalau prediksi tenaga kerja aktif naik, aturan apa yang perlu diperhatikan?"],
    )

    model_config = {"json_schema_extra": {"examples": [
        {
            "unit_id": "OPS001",
            "forecast_horizon": 7,
            "question": "Kalau prediksi tenaga kerja aktif naik, aturan apa yang perlu diperhatikan?",
        }
    ]}}


class Citation(BaseModel):
    """Document citation included in a Combined Tool answer."""

    document_name: str = Field(..., description="Original PDF filename.")
    page_number: int = Field(..., description="Source page number (1-indexed).")
    section_name: str | None = Field(default=None, description="Section heading if detected.")


class CombinedResult(BaseModel):
    """Payload returned inside ToolResponse.result for the Combined Tool."""

    answer: str = Field(
        ...,
        description="LLM-generated answer grounded in both forecast and regulation context.",
    )
    forecast_context: ForecastResult = Field(
        ...,
        description="Forecast data used as context for the LLM answer.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Regulation document citations referenced in the answer.",
    )
    has_regulation_context: bool = Field(
        default=True,
        description=(
            "False when the RAG Tool returned no relevant chunks. "
            "The answer was generated from forecast data only. "
            "ToolResponse.status will be 'partial' in this case."
        ),
    )
