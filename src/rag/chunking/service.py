"""
RAG Chunking Service — SK-RAG4

Splits parsed page text into fixed-size overlapping chunks, attaches
document and page metadata, and returns chunk dicts ready for Impala insert.

Strategy: character-based sliding window with word-boundary alignment.
  - CHUNK_SIZE:    target character count per chunk (≈ 512 tokens at ~4 chars/token).
  - CHUNK_OVERLAP: overlap between consecutive chunks to avoid cutting context.

Each returned dict has the keys expected by repository.insert_chunks():
  document_id, document_version, page_number, section_name, chunk_text.

chunk_id is assigned by repository.insert_chunks() — not generated here.

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common.logging import get_logger
from src.rag.pdf_parser.service import ParsedPage

logger = get_logger(__name__)

CHUNK_SIZE = 2048       # characters (~512 tokens)
CHUNK_OVERLAP = 256     # characters of overlap between adjacent chunks
MIN_CHUNK_CHARS = 50    # discard chunks shorter than this (artefacts / stubs)


@dataclass
class ChunkRecord:
    document_id: str
    document_version: str
    page_number: int
    section_name: str | None
    chunk_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_version": self.document_version,
            "page_number": self.page_number,
            "section_name": self.section_name,
            "chunk_text": self.chunk_text,
        }


def chunk(
    pages: list[ParsedPage],
    document_id: str,
    document_version: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """
    Split a list of parsed pages into overlapping text chunks.

    Each page is chunked independently so that chunks never span page
    boundaries — this preserves the page_number citation accuracy required
    by rules.md R13.

    Args:
        pages:            Output of pdf_parser.service.parse().
        document_id:      UUID from rag_meta.pdf_document_registry.
        document_version: Version tag (e.g. "v1").
        chunk_size:       Maximum characters per chunk.
        chunk_overlap:    Characters of overlap between adjacent chunks.

    Returns:
        List of ChunkRecord, ordered by (page_number, chunk index within page).
    """
    records: list[ChunkRecord] = []
    for page in pages:
        page_chunks = _split_text(page.text, chunk_size, chunk_overlap)
        for text in page_chunks:
            if len(text) < MIN_CHUNK_CHARS:
                continue
            records.append(ChunkRecord(
                document_id=document_id,
                document_version=document_version,
                page_number=page.page_number,
                section_name=page.section_name,
                chunk_text=text,
            ))

    logger.debug(
        "chunking document_id=%s pages=%d chunks=%d",
        document_id, len(pages), len(records),
    )
    return records


# ---------------------------------------------------------------------------
# Split implementation
# ---------------------------------------------------------------------------

def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping windows aligned to word boundaries.

    We advance by (chunk_size - overlap) characters each step but snap the
    boundary to the nearest whitespace so we never split mid-word.
    """
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            # Snap end to nearest whitespace to avoid mid-word cuts
            snap = text.rfind(" ", start, end)
            if snap > start:
                end = snap

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start += step

    return chunks
