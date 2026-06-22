"""
MCP/OpenAPI Tool Server — FastAPI application entry point.

This is the integration layer between Open WebUI and all backend services
(Impala, Qdrant, ML endpoints, LLM endpoints). Open WebUI calls tools here
via tool calling; it does not query any backend directly (rules.md R2).

Endpoints
---------
GET  /health                                                  Liveness + readiness
POST /tools/orchestrate/answer_question                       Orchestrator (register this in Open WebUI)
POST /tools/forecast/get_forecast_result                      Forecast Tool (internal)
POST /tools/rag/search_regulation                             RAG Tool (internal)
POST /tools/combined/answer_forecast_with_regulation_context  Combined Tool (internal)

OpenAPI spec (for Open WebUI tool registration):
  http://<TOOL_SERVER_HOST>:<PORT>/openapi.json
  http://<TOOL_SERVER_HOST>:<PORT>/docs           (Swagger UI)
  http://<TOOL_SERVER_HOST>:<PORT>/redoc          (ReDoc)

Running locally:
  uvicorn src.apps.tool_server.main:app --host 0.0.0.0 --port 8000 --reload

In CAI Application:
  Set the entrypoint to this file and expose port 8000.
  TODO (CAI environment): Set TOOL_SERVER_BASE_URL in project env vars to the
  CAI Application URL so Open WebUI can discover and call tools.
"""

import time
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.apps.tool_server.routers import combined, forecast, orchestrate, rag
from src.common.logging import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    s = get_settings()

    application = FastAPI(
        title="BPJSTK AI Workbench Tool Server",
        description=(
            "MCP/OpenAPI Tool Server for the Cloudera AI Workbench PoC. "
            "Exposes Forecast, RAG, and Combined tools to Open WebUI via tool calling. "
            "Register this server in Open WebUI by pointing it at "
            "`{TOOL_SERVER_BASE_URL}/openapi.json`."
        ),
        version="0.1.0",
        # Point Open WebUI's tool discovery at the correct path.
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        # Contact / licence metadata (optional but useful for Open WebUI display)
        contact={"name": "Cloudera Solution Engineering"},
        license_info={"name": "Internal PoC"},
    )

    # ------------------------------------------------------------------
    # Global exception handler — ensures every unhandled error returns
    # the standard tool response envelope rather than FastAPI's default
    # {"detail": "..."} shape, which Open WebUI may not parse correctly.
    # ------------------------------------------------------------------
    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled exception path=%s error=%s", request.url.path, exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "request_id": "unknown",
                "tool_name": "unknown",
                "status": "error",
                "result": None,
                "error_message": f"Internal server error: {exc}",
            },
        )

    # ------------------------------------------------------------------
    # Request timing middleware — logs latency for every request.
    # ------------------------------------------------------------------
    @application.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.monotonic()
        response = await call_next(request)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "method=%s path=%s status=%d ms=%d",
            request.method, request.url.path, response.status_code, elapsed_ms,
        )
        return response

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    # Orchestrator — the single tool registered in Open WebUI
    application.include_router(orchestrate.router, prefix="/tools/orchestrate", tags=["Orchestrator"])

    # Individual tools — called internally by the orchestrator (not registered in Open WebUI)
    application.include_router(forecast.router, prefix="/tools/forecast", tags=["Forecast Tool"])
    application.include_router(rag.router, prefix="/tools/rag", tags=["RAG Tool"])
    application.include_router(combined.router, prefix="/tools/combined", tags=["Combined Tool"])

    # ------------------------------------------------------------------
    # Health endpoint (registered on the app directly, not a router,
    # so it has no prefix and appears first in /docs)
    # ------------------------------------------------------------------
    @application.get(
        "/health",
        summary="Health check",
        description=(
            "Returns the liveness and readiness status of the Tool Server. "
            "Open WebUI and monitoring systems should poll this endpoint."
        ),
        tags=["Health"],
        response_model=dict,
    )
    async def health() -> dict[str, Any]:
        s = get_settings()
        return {
            "status": "ok",
            "service": "tool-server",
            "version": "0.1.0",
            "config": {
                "impala_host": s.impala_host or "NOT SET",
                "qdrant_url": s.qdrant_url,
                "ml_forecast_endpoint_configured": bool(s.ml_forecast_endpoint_url),
                "llm_endpoint_configured": bool(s.llm_endpoint_url),
                "embedding_endpoint_configured": bool(s.embedding_endpoint_url),
            },
        }

    logger.info("Tool Server application created. Docs: /docs  OpenAPI: /openapi.json")
    return application


app = create_app()
