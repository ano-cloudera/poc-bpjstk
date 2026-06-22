"""
Combined Forecast and Regulation Tool service layer — SK-TS4

Implements answer_forecast_with_regulation_context per BRD Section 14.3
and rules.md R15.

Composition rule (rules.md R15):
  1. Call Forecast Tool internally → get forecast_context (Impala or ML endpoint)
  2. Call RAG Tool internally → get regulatory chunks (Qdrant + Impala enrich)
  3. Build a single structured prompt with BOTH contexts separated
  4. Call LLM_ENDPOINT_URL ONCE with the combined prompt (BRD Section 8.4.2)
  5. Return answer + forecast_context + citations

This service MUST NOT duplicate Impala or Qdrant query logic — it reuses
the Forecast and RAG service functions directly (rules.md R15).

Status values in ToolResponse:
  "success"          — LLM answered with grounded context
  "partial"          — forecast succeeded but no regulation context found;
                       answer is forecast-only (RAG returned no_context_found)
  "error"            — forecast failed or unexpected error; result is None

LLM call is required: unlike the RAG Tool (where LLM is optional), the
Combined Tool's whole purpose is to synthesise both contexts into a single
answer. If LLM_ENDPOINT_URL is not configured, the tool returns a structured
"llm_not_configured" error so the caller can surface a clear message rather
than silently returning nothing.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

import httpx

from src.common.logging import get_logger
from src.common.request_id import generate_prefixed
from src.config.settings import get_settings
from src.impala.repository import insert_tool_call_audit
from src.tools.forecast_tool.service import get_forecast_result
from src.tools.rag_tool.service import search_regulation
from src.tools.schemas import (
    Citation,
    CombinedRequest,
    CombinedResult,
    ForecastRequest,
    ForecastResult,
    RAGRequest,
    RegulationChunk,
    ToolResponse,
)

logger = get_logger(__name__)

TOOL_NAME = "answer_forecast_with_regulation_context"

_LLM_TIMEOUT = 90.0   # combined prompt is longer; allow more time than RAG-only

_SYSTEM_PROMPT = (
    "Kamu adalah asisten operasional BPJSTK yang akurat dan berdasarkan fakta. "
    "Kamu diberikan DUA jenis konteks:\n"
    "1. DATA PREDIKSI: hasil prediksi tenaga kerja aktif dari model ML.\n"
    "2. KONTEKS REGULASI: kutipan dari dokumen peraturan operasional.\n\n"
    "Jawab pertanyaan pengguna dengan menggabungkan kedua konteks tersebut. "
    "Selalu rujuk angka prediksi secara spesifik dan kutip nama dokumen serta nomor halaman "
    "untuk setiap peraturan yang kamu sebutkan. "
    "Jika salah satu konteks tidak tersedia, nyatakan secara eksplisit bahwa "
    "informasi tersebut tidak dapat ditemukan — jangan mengarang."
)


def answer_forecast_with_regulation_context(
    request: CombinedRequest,
) -> ToolResponse[CombinedResult]:
    """
    Answer a question that requires both forecast data and regulation context.

    Calls Forecast Tool and RAG Tool internally, combines both contexts into a
    single LLM prompt, and returns the grounded answer.
    """
    request_id = generate_prefixed("combined")
    start_time = time.monotonic()

    logger.info(
        "tool=%s request_id=%s unit_id=%s horizon=%d question='%s'",
        TOOL_NAME, request_id, request.unit_id,
        request.forecast_horizon, request.question[:80],
    )

    try:
        # ------------------------------------------------------------------
        # Step 1: Forecast Tool (rules.md R15 — no duplicated Impala logic)
        # ------------------------------------------------------------------
        forecast_start = date.today() + timedelta(days=1)
        forecast_end = forecast_start + timedelta(days=request.forecast_horizon - 1)

        forecast_response = get_forecast_result(
            ForecastRequest(
                unit_id=request.unit_id,
                start_date=forecast_start,
                end_date=forecast_end,
                forecast_horizon=request.forecast_horizon,
            )
        )

        if forecast_response.status == "error" or forecast_response.result is None:
            raise RuntimeError(
                f"Forecast Tool failed: {forecast_response.error_message}"
            )

        forecast_ctx: ForecastResult = forecast_response.result
        logger.info(
            "tool=%s request_id=%s forecast_rows=%d model=%s source=%s",
            TOOL_NAME, request_id,
            len(forecast_ctx.forecasts), forecast_ctx.model_version, forecast_ctx.source,
        )

        # ------------------------------------------------------------------
        # Step 2: RAG Tool (rules.md R15 — no duplicated Qdrant logic)
        # ------------------------------------------------------------------
        rag_response = search_regulation(
            RAGRequest(query=request.question, top_k=5)
        )

        # "no_context_found" is a valid non-error outcome — proceed with
        # forecast-only context and surface a "partial" status.
        if rag_response.status == "error" or rag_response.result is None:
            raise RuntimeError(
                f"RAG Tool failed: {rag_response.error_message}"
            )

        rag_chunks: list[RegulationChunk] = rag_response.result.chunks
        has_regulation_context = len(rag_chunks) > 0

        logger.info(
            "tool=%s request_id=%s rag_status=%s rag_chunks=%d",
            TOOL_NAME, request_id, rag_response.status, len(rag_chunks),
        )

        # ------------------------------------------------------------------
        # Step 3: Citations from RAG chunks
        # ------------------------------------------------------------------
        citations: list[Citation] = [
            Citation(
                document_name=c.document_name,
                page_number=c.page_number,
                section_name=c.section_name,
            )
            for c in rag_chunks
        ]

        # ------------------------------------------------------------------
        # Step 4: LLM call — one prompt combining both contexts
        # ------------------------------------------------------------------
        s = get_settings()
        if not s.llm_endpoint_url:
            raise RuntimeError(
                "LLM_ENDPOINT_URL is not configured. "
                "Set this environment variable to the LLM Model Deployment endpoint URL."
            )

        prompt = _build_prompt(
            question=request.question,
            forecast_ctx=forecast_ctx,
            rag_chunks=rag_chunks,
        )

        answer = _call_llm(prompt, s.llm_endpoint_url, s.llm_endpoint_api_key)

        logger.info(
            "tool=%s request_id=%s answer_len=%d has_regulation=%s",
            TOOL_NAME, request_id, len(answer), has_regulation_context,
        )

        result = CombinedResult(
            answer=answer,
            forecast_context=forecast_ctx,
            citations=citations,
            has_regulation_context=has_regulation_context,
        )

        final_status = "success" if has_regulation_context else "partial"

        _write_audit(
            request_id=request_id,
            question=request.question,
            status="SUCCESS",
            response_time_ms=int((time.monotonic() - start_time) * 1000),
        )

        return ToolResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status=final_status,
            result=result,
        )

    except Exception as exc:
        response_ms = int((time.monotonic() - start_time) * 1000)
        logger.error(
            "tool=%s request_id=%s error=%s",
            TOOL_NAME, request_id, exc, exc_info=True,
        )
        _write_audit(
            request_id=request_id,
            question=request.question,
            status="ERROR",
            response_time_ms=response_ms,
        )
        return ToolResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status="error",
            error_message=str(exc),
        )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(
    question: str,
    forecast_ctx: ForecastResult,
    rag_chunks: list[RegulationChunk],
) -> dict[str, Any]:
    """
    Build the structured LLM prompt per BRD Section 8.4.2.

    Forecast data and regulation chunks are kept in SEPARATE context fields
    so the LLM can distinguish between them and cite each appropriately.

    Prompt structure:
      system_prompt     — role and grounding instructions
      user_question     — verbatim user question
      forecast_context  — unit_id, horizon, model, per-day predictions
      retrieved_context — regulation chunk list (text + citation metadata)
    """
    # Summarise forecast as structured data — not a pre-baked sentence —
    # so the LLM can decide how to express the numbers.
    forecast_summary: dict[str, Any] = {
        "unit_id": forecast_ctx.unit_id,
        "model_version": forecast_ctx.model_version,
        "source": forecast_ctx.source,
        "forecast_horizon_days": forecast_ctx.forecast_horizon,
        "predictions": [
            {
                "date": f.forecast_date,
                "predicted_active_workforce": f.predicted_active_workforce,
                "lower_bound": f.lower_bound,
                "upper_bound": f.upper_bound,
            }
            for f in forecast_ctx.forecasts
        ],
    }

    # Each regulation chunk carries its citation inline so the LLM can
    # reference the source document and page without a separate lookup.
    regulation_context = [
        {
            "text": c.text,
            "document_name": c.document_name,
            "page_number": c.page_number,
            "section_name": c.section_name,
        }
        for c in rag_chunks
    ]

    return {
        "system_prompt": _SYSTEM_PROMPT,
        "user_question": question,
        "forecast_context": forecast_summary,
        "retrieved_context": regulation_context,
    }


# ---------------------------------------------------------------------------
# LLM endpoint call (BRD Section 8.4.2)
# ---------------------------------------------------------------------------

def _call_llm(
    prompt: dict[str, Any],
    llm_url: str,
    api_key: str,
) -> str:
    """
    POST the combined prompt to the LLM Model Deployment endpoint.

    Expected response:
      {"answer": "...", "citations": [...], "model_version": "...", "request_id": "..."}

    Raises:
        httpx.HTTPError:       on non-2xx response.
        httpx.TimeoutException: on timeout.
        ValueError:            if response is missing the "answer" key.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    with httpx.Client(timeout=_LLM_TIMEOUT) as client:
        resp = client.post(llm_url, json=prompt, headers=headers)
        resp.raise_for_status()

    data: dict[str, Any] = resp.json()
    if "answer" not in data:
        raise ValueError(
            f"LLM endpoint response missing 'answer' key. Got: {list(data.keys())}"
        )
    return str(data["answer"])


# ---------------------------------------------------------------------------
# Audit (best-effort — rules.md R16)
# ---------------------------------------------------------------------------

def _write_audit(
    request_id: str,
    question: str,
    status: str,
    response_time_ms: int,
) -> None:
    try:
        insert_tool_call_audit(
            request_id=request_id,
            user_id="anonymous",
            tool_name=TOOL_NAME,
            question=question,
            status=status,
            response_time_ms=response_time_ms,
        )
    except Exception as exc:
        logger.warning(
            "audit_write_failed request_id=%s error=%s (non-fatal)",
            request_id, exc,
        )
