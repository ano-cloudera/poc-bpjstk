"""
RAG Tool router — mounted at /tools/rag in main.py.
"""

from fastapi import APIRouter

from src.tools.rag_tool.service import search_regulation
from src.tools.schemas import RAGRequest, RAGResult, ToolResponse

router = APIRouter()


@router.post(
    "/search_regulation",
    summary="Search regulation documents",
    description=(
        "Performs semantic search over indexed regulation and operational PDF documents. "
        "Returns the top-k most relevant document chunks and an LLM-generated answer "
        "grounded in those chunks. "
        "If no relevant chunks are found, result.answer is null — "
        "the caller must treat this as 'supporting context was not found' (rules.md R13). "
        "(BRD Section 14.2)"
    ),
    response_model=ToolResponse[RAGResult],
    response_model_exclude_none=False,
)
def rag_endpoint(request: RAGRequest) -> ToolResponse[RAGResult]:
    return search_regulation(request)
