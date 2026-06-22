"""
Orchestrator service — intent classification and tool routing.

Single entry point for all user questions. The orchestrator:
  1. Classifies the user's intent via LLM (classify-only prompt, fast)
  2. Routes to the appropriate tool service based on classified intent
  3. Returns a unified OrchestratorResponse

Intent categories:
  forecast    → get_forecast_result       (workforce prediction queries)
  regulation  → search_regulation         (peraturan, regulasi, kebijakan)
  combined    → answer_forecast_with_regulation_context (both data + aturan)
  unknown     → returns a clear "cannot classify" message without hallucinating

Routing is done server-side so Open WebUI only needs to register one tool:
  POST /tools/orchestrate

This means routing logic is versioned in code, auditable, and testable —
not embedded in a system prompt where LLM behavior may drift across model
updates.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from typing import Any

import httpx

from src.common.logging import get_logger
from src.common.request_id import generate_prefixed
from src.config.settings import get_settings
from src.guardrails.service import get_guardrails
from src.impala.repository import insert_tool_call_audit
from src.tools.combined_tool.service import answer_forecast_with_regulation_context
from src.tools.forecast_tool.service import get_forecast_result
from src.tools.rag_tool.service import search_regulation
from src.tools.schemas import (
    CombinedRequest,
    ForecastRequest,
    RAGRequest,
    ToolResponse,
)
from src.tools.orchestrator.schemas import (
    IntentClassification,
    OrchestratorRequest,
    OrchestratorResponse,
)

logger = get_logger(__name__)

TOOL_NAME = "answer_question"

_CLASSIFIER_TIMEOUT = 15.0

# ---------------------------------------------------------------------------
# System prompt for intent classification (classify only — no answer generation)
# ---------------------------------------------------------------------------

_CLASSIFIER_SYSTEM_PROMPT = """Kamu adalah classifier intent untuk sistem BPJSTK AI.

Tugasmu HANYA mengklasifikasikan pertanyaan pengguna ke salah satu dari 4 kategori berikut:

1. "forecast"
   Gunakan ketika pertanyaan tentang:
   - Prediksi / forecast tenaga kerja aktif
   - Jumlah karyawan yang dibutuhkan di periode tertentu
   - Perencanaan kapasitas SDM unit tertentu
   - Tren ketenagakerjaan berdasarkan data historis

2. "regulation"
   Gunakan ketika pertanyaan tentang:
   - Peraturan, regulasi, PP, UU, kebijakan ketenagakerjaan
   - Aturan pesangon, JHT, JP, BPJS Ketenagakerjaan
   - SOP operasional, prosedur, ketentuan internal
   - Definisi atau penjelasan pasal / ketentuan hukum

3. "combined"
   Gunakan ketika pertanyaan membutuhkan KEDUANYA sekaligus:
   - "bagaimana kondisi tenaga kerja unit X sesuai regulasi yang berlaku?"
   - "apakah prediksi SDM kita sudah sesuai aturan pemerintah?"
   - Pertanyaan yang menyebut data/angka DAN peraturan secara bersamaan

4. "unknown"
   Gunakan ketika pertanyaan di luar domain BPJSTK (cuaca, resep masakan, dll)
   atau tidak dapat diklasifikasikan dengan yakin.

PENTING:
- Kembalikan HANYA JSON valid, tidak ada teks lain sebelum atau sesudah JSON
- Format response WAJIB:
  {"intent": "<forecast|regulation|combined|unknown>", "confidence": <0.0-1.0>, "reason": "<1 kalimat singkat>"}
- Untuk "forecast" dan "combined", ekstrak unit_id jika disebutkan (contoh: "unit 101", "OPS001")
- Format lengkap dengan unit_id:
  {"intent": "forecast", "confidence": 0.95, "reason": "...", "unit_id": "OPS001", "forecast_horizon": 7}
"""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def orchestrate(request: OrchestratorRequest) -> OrchestratorResponse:
    """
    Classify intent and route to the appropriate tool service.

    This is the single function called by the /tools/orchestrate endpoint.
    """
    request_id = generate_prefixed("orch")
    start_time = time.monotonic()

    logger.info(
        "tool=%s request_id=%s question='%s' unit_id=%s",
        TOOL_NAME, request_id, request.question[:100], request.unit_id,
    )

    try:
        # Step 1: Guardrails — screen before any LLM or tool call
        guard = get_guardrails().screen_question(request.question)
        if guard.action == "block":
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            _write_audit(
                request_id=request_id,
                question=request.question,
                status="BLOCKED",
                response_time_ms=elapsed_ms,
                intent="blocked",
            )
            return OrchestratorResponse(
                request_id=request_id,
                tool_name=TOOL_NAME,
                status="blocked",
                intent="blocked",
                confidence=1.0,
                result=None,
                error_message=guard.message,
            )

        # Step 2: Classify intent
        classification = _classify_intent(request.question, request_id)
        logger.info(
            "tool=%s request_id=%s intent=%s confidence=%.2f reason='%s'",
            TOOL_NAME, request_id,
            classification.intent, classification.confidence, classification.reason,
        )

        # Prefer unit_id from request; fall back to what classifier extracted
        unit_id = request.unit_id or classification.unit_id or "OPS001"
        forecast_horizon = request.forecast_horizon or classification.forecast_horizon or 7

        # Step 2: Route to tool
        if classification.intent == "forecast":
            tool_response = _route_forecast(
                request_id, request.question, unit_id, forecast_horizon
            )
        elif classification.intent == "regulation":
            tool_response = _route_regulation(request_id, request.question, request.top_k)
        elif classification.intent == "combined":
            tool_response = _route_combined(
                request_id, request.question, unit_id, forecast_horizon
            )
        else:
            # unknown intent — return a clear non-hallucinated message
            return _unknown_response(request_id, request.question, classification.reason, start_time)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        # Step 4: Redact PII from answer text if present
        if tool_response.result and hasattr(tool_response.result, "answer") and tool_response.result.answer:
            answer_decision = get_guardrails().protect_answer_text(tool_response.result.answer)
            if answer_decision.action in ("redact", "allow") and answer_decision.message:
                tool_response.result.answer = answer_decision.message

        _write_audit(
            request_id=request_id,
            question=request.question,
            status="SUCCESS" if tool_response.status != "error" else "ERROR",
            response_time_ms=elapsed_ms,
            intent=classification.intent,
        )

        return OrchestratorResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status=tool_response.status,
            intent=classification.intent,
            confidence=classification.confidence,
            result=tool_response.result,
            error_message=tool_response.error_message,
        )

    except Exception as exc:
        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        logger.error(
            "tool=%s request_id=%s error=%s",
            TOOL_NAME, request_id, exc, exc_info=True,
        )
        _write_audit(
            request_id=request_id,
            question=request.question,
            status="ERROR",
            response_time_ms=elapsed_ms,
            intent="error",
        )
        return OrchestratorResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status="error",
            intent="error",
            confidence=0.0,
            result=None,
            error_message=str(exc),
        )


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

def _classify_intent(question: str, request_id: str) -> IntentClassification:
    """
    Call the LLM endpoint with a classification-only prompt.

    Returns IntentClassification. Falls back to "unknown" if the LLM call
    fails or returns invalid JSON — never raises.
    """
    s = get_settings()

    if not s.llm_endpoint_url:
        logger.warning(
            "request_id=%s LLM_ENDPOINT_URL not set — falling back to keyword classification",
            request_id,
        )
        return _keyword_classify(question)

    payload = {
        "system_prompt": _CLASSIFIER_SYSTEM_PROMPT,
        "user_question": question,
        "task": "classify_intent_only",
    }
    headers = {"Content-Type": "application/json"}
    if s.llm_endpoint_api_key:
        headers["Authorization"] = f"Bearer {s.llm_endpoint_api_key}"

    try:
        with httpx.Client(timeout=_CLASSIFIER_TIMEOUT) as client:
            resp = client.post(s.llm_endpoint_url, json=payload, headers=headers)
            resp.raise_for_status()

        data = resp.json()
        # LLM may return {"answer": "{...json...}"} or the JSON directly
        raw = data.get("answer") or data.get("result") or data
        if isinstance(raw, str):
            raw = json.loads(raw)

        return IntentClassification(
            intent=raw.get("intent", "unknown"),
            confidence=float(raw.get("confidence", 0.5)),
            reason=raw.get("reason", ""),
            unit_id=raw.get("unit_id"),
            forecast_horizon=raw.get("forecast_horizon"),
        )

    except Exception as exc:
        logger.warning(
            "request_id=%s intent_classification_failed error=%s — using keyword fallback",
            request_id, exc,
        )
        return _keyword_classify(question)


def _keyword_classify(question: str) -> IntentClassification:
    """
    Simple keyword-based fallback when LLM is unavailable.
    Not a replacement for LLM classification — only used as last resort.
    """
    q = question.lower()

    forecast_keywords = [
        "prediksi", "forecast", "proyeksi", "kebutuhan tenaga", "jumlah karyawan",
        "perencanaan sdm", "berapa orang", "workforce", "kapasitas sdm",
    ]
    regulation_keywords = [
        "peraturan", "regulasi", "aturan", "pp ", "uu ", "undang", "kebijakan",
        "ketentuan", "pasal", "jht", "jp ", "bpjs", "pesangon", "sop", "prosedur",
    ]

    has_forecast = any(k in q for k in forecast_keywords)
    has_regulation = any(k in q for k in regulation_keywords)

    if has_forecast and has_regulation:
        return IntentClassification(intent="combined", confidence=0.7, reason="keyword match: forecast + regulation")
    elif has_forecast:
        return IntentClassification(intent="forecast", confidence=0.7, reason="keyword match: forecast")
    elif has_regulation:
        return IntentClassification(intent="regulation", confidence=0.7, reason="keyword match: regulation")
    else:
        return IntentClassification(intent="unknown", confidence=0.5, reason="no matching keywords")


# ---------------------------------------------------------------------------
# Tool routers
# ---------------------------------------------------------------------------

def _route_forecast(
    request_id: str,
    question: str,
    unit_id: str,
    forecast_horizon: int,
) -> ToolResponse:
    start = date.today() + timedelta(days=1)
    end = start + timedelta(days=forecast_horizon - 1)
    return get_forecast_result(
        ForecastRequest(
            unit_id=unit_id,
            start_date=start,
            end_date=end,
            forecast_horizon=forecast_horizon,
        )
    )


def _route_regulation(request_id: str, question: str, top_k: int | None) -> ToolResponse:
    return search_regulation(RAGRequest(query=question, top_k=top_k or 5))


def _route_combined(
    request_id: str,
    question: str,
    unit_id: str,
    forecast_horizon: int,
) -> ToolResponse:
    return answer_forecast_with_regulation_context(
        CombinedRequest(
            unit_id=unit_id,
            forecast_horizon=forecast_horizon,
            question=question,
        )
    )


def _unknown_response(
    request_id: str,
    question: str,
    reason: str,
    start_time: float,
) -> OrchestratorResponse:
    elapsed_ms = int((time.monotonic() - start_time) * 1000)
    _write_audit(
        request_id=request_id,
        question=question,
        status="UNKNOWN",
        response_time_ms=elapsed_ms,
        intent="unknown",
    )
    return OrchestratorResponse(
        request_id=request_id,
        tool_name=TOOL_NAME,
        status="unknown_intent",
        intent="unknown",
        confidence=0.0,
        result=None,
        error_message=(
            "Pertanyaan Anda tidak dapat diklasifikasikan ke dalam domain BPJSTK. "
            "Silakan tanyakan tentang prediksi tenaga kerja atau peraturan ketenagakerjaan. "
            f"({reason})"
        ),
    )


# ---------------------------------------------------------------------------
# Audit (best-effort — rules.md R16)
# ---------------------------------------------------------------------------

def _write_audit(
    request_id: str,
    question: str,
    status: str,
    response_time_ms: int,
    intent: str = "",
) -> None:
    try:
        insert_tool_call_audit(
            request_id=request_id,
            user_id="anonymous",
            tool_name=f"{TOOL_NAME}:{intent}",
            question=question,
            status=status,
            response_time_ms=response_time_ms,
        )
    except Exception as exc:
        logger.warning(
            "audit_write_failed request_id=%s error=%s (non-fatal)",
            request_id, exc,
        )
