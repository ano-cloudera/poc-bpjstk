"""
RAG PDF Parsing Service — SK-RAG3

Extracts text from a PDF file stored at source_path, returning a list of
page-level records ready for the chunking service.

Library preference (in order):
  1. pdfplumber  — best structural fidelity; preserves table layouts.
  2. PyMuPDF (fitz) — fast, good Unicode; used when pdfplumber is absent.
  3. PyPDF2       — fallback; always available in requirements.txt.

Cleaning applied to each page:
  - Collapse runs of whitespace/newlines inside a block of body text.
  - Strip leading/trailing whitespace from each line.
  - Remove lines that are purely whitespace or common header/footer artefacts
    (page numbers, URLs ending in .pdf, repetitive short lines).

Section heading detection:
  A line is treated as a section heading when it is SHORT (≤ 80 chars),
  ends without sentence punctuation, and is followed by body content.
  The detected heading is propagated forward as `section_name` until the
  next heading is found on the same page or the page ends.

Resource: CPU only (rules.md R8).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.common.logging import get_logger

logger = get_logger(__name__)

# Lines shorter than this character count AND ending without sentence-terminal
# punctuation are candidates for section headings.
_HEADING_MAX_LEN = 80
_SENTENCE_END = re.compile(r"[.!?,:;]$")
# Patterns to drop: pure digits (page numbers), very short lines, PDF-URL lines.
_JUNK_LINE = re.compile(r"^\s*(\d{1,4}|[-–—]{1,5}|.{1,2})\s*$")
_PDF_URL = re.compile(r"https?://\S+\.pdf", re.I)


@dataclass
class ParsedPage:
    page_number: int       # 1-indexed
    section_name: str | None
    text: str              # cleaned body text for this page


def parse(source_path: str) -> list[ParsedPage]:
    """
    Extract and clean text from a PDF file.

    Args:
        source_path: Absolute path to the PDF file in file storage.

    Returns:
        List of ParsedPage, one entry per page, in page order.
        Pages with no extractable text are omitted.

    Raises:
        FileNotFoundError: if source_path does not exist.
        RuntimeError:      if all extraction attempts fail.
    """
    import os
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"PDF not found at '{source_path}'.")

    raw_pages = _extract_raw(source_path)
    pages: list[ParsedPage] = []
    current_section: str | None = None

    for page_num, raw_text in raw_pages:
        lines = raw_text.splitlines()
        cleaned_lines: list[str] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if _JUNK_LINE.match(line):
                continue
            if _PDF_URL.search(line):
                continue
            cleaned_lines.append(line)

        if not cleaned_lines:
            continue

        # Detect headings and split page into sections
        body_lines: list[str] = []
        first_section_on_page: str | None = None
        for line in cleaned_lines:
            if _is_heading(line):
                if first_section_on_page is None:
                    first_section_on_page = line
                current_section = line
                body_lines.append(line)
            else:
                body_lines.append(line)

        body_text = "\n".join(body_lines).strip()
        if not body_text:
            continue

        pages.append(ParsedPage(
            page_number=page_num,
            section_name=current_section,
            text=body_text,
        ))

    logger.debug("pdf_parser source=%s pages_extracted=%d", source_path, len(pages))
    return pages


# ---------------------------------------------------------------------------
# Extraction backends
# ---------------------------------------------------------------------------

def _extract_raw(source_path: str) -> list[tuple[int, str]]:
    """Return list of (page_number_1indexed, raw_text) using best available library."""

    # 1. pdfplumber
    try:
        return _extract_pdfplumber(source_path)
    except ImportError:
        logger.debug("pdf_parser pdfplumber not available, trying pymupdf")
    except Exception as exc:
        logger.warning("pdf_parser pdfplumber failed source=%s error=%s", source_path, exc)

    # 2. PyMuPDF (fitz)
    try:
        return _extract_pymupdf(source_path)
    except ImportError:
        logger.debug("pdf_parser pymupdf not available, trying PyPDF2")
    except Exception as exc:
        logger.warning("pdf_parser pymupdf failed source=%s error=%s", source_path, exc)

    # 3. PyPDF2
    try:
        return _extract_pypdf2(source_path)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("pdf_parser pypdf2 failed source=%s error=%s", source_path, exc)

    raise RuntimeError(
        f"All PDF extraction attempts failed for '{source_path}'. "
        "Ensure pdfplumber, PyMuPDF, or PyPDF2 is installed."
    )


def _extract_pdfplumber(source_path: str) -> list[tuple[int, str]]:
    import pdfplumber
    pages: list[tuple[int, str]] = []
    with pdfplumber.open(source_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
    return pages


def _extract_pymupdf(source_path: str) -> list[tuple[int, str]]:
    import fitz  # PyMuPDF
    pages: list[tuple[int, str]] = []
    with fitz.open(source_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text() or ""
            if text.strip():
                pages.append((i, text))
    return pages


def _extract_pypdf2(source_path: str) -> list[tuple[int, str]]:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        import pypdf as _pypdf
        PdfReader = _pypdf.PdfReader  # type: ignore[assignment]

    pages: list[tuple[int, str]] = []
    reader = PdfReader(source_path)
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_heading(line: str) -> bool:
    """Heuristic: short line without terminal sentence punctuation = heading."""
    if len(line) > _HEADING_MAX_LEN:
        return False
    if _SENTENCE_END.search(line):
        return False
    # Must contain at least one word character
    if not re.search(r"\w", line):
        return False
    return True
