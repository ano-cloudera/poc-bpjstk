"""
RAG Tool service layer — SK-TS3

Implements search_regulation per BRD Section 14.2 and rules.md R13.

Flow:
  1. Call retrieval service → embed query → search Qdrant → enrich from Impala.
  2. If zero chunks returned, set result.answer = None and status = "no_context_found".
     The caller (Open WebUI / Combined Tool) must surface this as
     "supporting context was not found" — never hallucinate (rules.md R13).
  3. If chunks found, call LLM endpoint with a grounded prompt.
     If LLM endpoint is not configured, return chunks only (answer = None).
  4. Write audit row to rag_meta.tool_call_audit (best-effort, rules.md R16).

Status values in ToolResponse:
  "success"          — chunks found and (if endpoint configured) answer generated
  "no_context_found" — Qdrant returned zero results; answer is None
  "error"            — unexpected failure; result is None
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from src.common.logging import get_logger
from src.common.request_id import generate_prefixed
from src.config.settings import get_settings
from src.impala.repository import insert_tool_call_audit
from src.rag.retrieval.service import RetrievedChunk, retrieve
from src.tools.schemas import (
    RAGRequest,
    RAGResult,
    RegulationChunk,
    ToolResponse,
)

logger = get_logger(__name__)

TOOL_NAME = "search_regulation"

NO_CONTEXT_ANSWER: str | None = None   # rules.md R13: None signals no grounding context

_LLM_TIMEOUT = 60.0

# System prompt injected before the retrieved chunks.
_SYSTEM_PROMPT = (
    "Kamu adalah asisten regulasi operasional BPJSTK yang tepat dan faktual. "
    "Jawab HANYA berdasarkan konteks dokumen yang diberikan. "
    "Jika konteks tidak cukup, katakan bahwa informasi tidak ditemukan dalam dokumen. "
    "Sertakan referensi halaman dan bagian dokumen dalam jawaban."
)


def search_regulation(request: RAGRequest) -> ToolResponse[RAGResult]:
    """
    Semantic search over indexed regulation documents.

    Retrieves top-k document chunks from Qdrant, enriches them with Impala
    metadata, then optionally calls the LLM endpoint to generate a grounded answer.
    """
    request_id = generate_prefixed("rag")
    start_time = time.monotonic()

    logger.info(
        "tool=%s request_id=%s query='%s' top_k=%d category=%s",
        TOOL_NAME, request_id, request.query[:80], request.top_k, request.category,
    )

    try:
        # ------------------------------------------------------------------
        # Step 1: Retrieve — embed → Qdrant search → Impala enrich
        # ------------------------------------------------------------------
        retrieved: list[RetrievedChunk] = retrieve(
            query=request.query,
            top_k=request.top_k,
            category=request.category,
        )

        # ------------------------------------------------------------------
        # Step 2: No-context path (rules.md R13)
        # ------------------------------------------------------------------
        if not retrieved:
            logger.info(
                "tool=%s request_id=%s qdrant_hits=0 status=no_context_found",
                TOOL_NAME, request_id,
            )
            result = RAGResult(
                query=request.query,
                chunks=[],
                answer=NO_CONTEXT_ANSWER,
            )
            _write_audit(
                request_id=request_id,
                question=request.query,
                status="NO_CONTEXT",
                response_time_ms=int((time.monotonic() - start_time) * 1000),
            )
            return ToolResponse(
                request_id=request_id,
                tool_name=TOOL_NAME,
                status="no_context_found",
                result=result,
            )

        # ------------------------------------------------------------------
        # Step 3: Map to schema chunks
        # ------------------------------------------------------------------
        chunks: list[RegulationChunk] = [
            RegulationChunk(
                chunk_id=rc.chunk_id,
                document_name=rc.document_name,
                page_number=rc.page_number,
                section_name=rc.section_name,
                text=rc.chunk_text,
                score=round(rc.score, 6),
            )
            for rc in retrieved
        ]

        logger.info(
            "tool=%s request_id=%s qdrant_hits=%d",
            TOOL_NAME, request_id, len(chunks),
        )

        # ------------------------------------------------------------------
        # Step 4: LLM answer (best-effort — skipped if endpoint not configured)
        # ------------------------------------------------------------------
        answer: str | None = None
        s = get_settings()
        if s.llm_endpoint_url:
            try:
                answer = _call_llm(
                    query=request.query,
                    chunks=retrieved,
                    llm_url=s.llm_endpoint_url,
                    api_key=s.llm_endpoint_api_key,
                )
                logger.info(
                    "tool=%s request_id=%s llm_answer_len=%d",
                    TOOL_NAME, request_id, len(answer),
                )
            except Exception as llm_exc:
                # LLM failure is non-fatal: return chunks without an answer
                # rather than failing the whole tool call.
                logger.warning(
                    "tool=%s request_id=%s llm_failed error=%s (returning chunks only)",
                    TOOL_NAME, request_id, llm_exc,
                )
        else:
            logger.debug(
                "tool=%s request_id=%s llm_endpoint_not_configured skipping_llm",
                TOOL_NAME, request_id,
            )

        result = RAGResult(
            query=request.query,
            chunks=chunks,
            answer=answer,
        )

        _write_audit(
            request_id=request_id,
            question=request.query,
            status="SUCCESS",
            response_time_ms=int((time.monotonic() - start_time) * 1000),
        )

        return ToolResponse(
            request_id=request_id,
            tool_name=TOOL_NAME,
            status="success",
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
            question=request.query,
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
# LLM endpoint call (BRD Section 8.4.2)
# ---------------------------------------------------------------------------

def _call_llm(
    query: str,
    chunks: list[RetrievedChunk],
    llm_url: str,
    api_key: str,
) -> str:
    """
    Call the LLM Model Deployment endpoint with a grounded prompt.

    Input contract (BRD Section 8.4.2):
      POST {LLM_ENDPOINT_URL}
      {
        "system_prompt": "...",
        "user_question": "...",
        "retrieved_context": [{"text": "...", "document_name": "...", "page_number": ..., "section_name": "..."}],
        "forecast_context": {}
      }

    Response contract:
      {"answer": "...", "citations": [...], "model_version": "...", "request_id": "..."}

    Raises:
        httpx.HTTPError:  on non-2xx response.
        httpx.TimeoutException: on timeout.
        ValueError:       if response is missing the "answer" key.
    """
    retrieved_context = [
        {
            "text": rc.chunk_text,
            "document_name": rc.document_name,
            "page_number": rc.page_number,
            "section_name": rc.section_name,
        }
        for rc in chunks
    ]

    payload: dict[str, Any] = {
        "system_prompt": _SYSTEM_PROMPT,
        "user_question": query,
        "retrieved_context": retrieved_context,
        "forecast_context": {},
    }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    with httpx.Client(timeout=_LLM_TIMEOUT) as client:
        resp = client.post(llm_url, json=payload, headers=headers)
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
