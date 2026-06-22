"""
CAI Job: PDF Indexing Pipeline — polling + parse + chunk + embed + upsert (SK-RAG2–6)

Single entry point for the full PDF indexing pipeline.
Implements the scheduled polling pattern (rules.md R7) — no event triggers.

On each run:
  1. Poll Impala for documents with status = 'NEW'
  2. For each document:
     a. Set status → PROCESSING
     b. Parse PDF text from source_path
     c. Split text into overlapping chunks
     d. Register chunks in rag_meta.pdf_chunk_registry (embedding_status=PENDING)
     e. Embed chunks (remote endpoint → sentence-transformers → placeholder)
     f. Upsert vectors to Qdrant; create collection if needed
     g. Mark each chunk EMBEDDED + write vector_id
     h. Insert row in rag_meta.vector_index_status
     i. Set document status → INDEXED
  3. On any step failure: set document status → ERROR with error_message

Run this job on a schedule (e.g., every 15 minutes via CAI Job scheduler).
Documents that error are left in ERROR status and are not retried automatically;
reset their status to NEW in Impala to re-queue them.

Resource: CPU only (rules.md R8). Embedding may call a GPU endpoint over HTTP,
but this process itself uses no GPU.

Usage (local):
    python jobs/pdf_indexing_job.py
    python jobs/pdf_indexing_job.py --document-id <uuid>   # process one specific doc
    python jobs/pdf_indexing_job.py --dry-run              # log NEW docs without processing

Usage (CAI Job):
    Set script path to jobs/pdf_indexing_job.py in the CAI Job config.
    Configure a schedule (e.g., */15 * * * *) for polling.
    All configuration is read from environment variables.

Exit codes:
    0 — success (zero or more documents indexed, none errored)
    1 — one or more documents errored during indexing
    2 — configuration or connectivity error before any processing started
"""

from __future__ import annotations

import argparse
import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.common.logging import get_logger, job_timer, log_job_result
from src.impala.client import ImpalaClientError

logger = get_logger(__name__)
JOB_NAME = "pdf_indexing_job"


def main(
    document_id: str | None = None,
    dry_run: bool = False,
) -> int:
    from src.rag.indexing.service import index_document, run_pending
    from src.impala.repository import get_document_by_id, get_new_documents

    logger.info(
        "job=%s start document_id=%s dry_run=%s",
        JOB_NAME, document_id or "all-NEW", dry_run,
    )

    with job_timer() as timer:
        try:
            # ------------------------------------------------------------------
            # Dry-run: list NEW documents without processing them
            # ------------------------------------------------------------------
            if dry_run:
                docs = ([get_document_by_id(document_id)]
                        if document_id else get_new_documents())
                docs = [d for d in docs if d is not None]
                logger.info(
                    "job=%s dry_run new_documents=%d",
                    JOB_NAME, len(docs),
                )
                for d in docs:
                    logger.info(
                        "  document_id=%s name=%s status=%s",
                        d["document_id"], d["document_name"], d["status"],
                    )
                log_job_result(
                    logger, JOB_NAME, "SUCCESS",
                    input_count=len(docs), output_count=0,
                    duration_seconds=timer["elapsed"],
                )
                return 0

            # ------------------------------------------------------------------
            # Single-document mode
            # ------------------------------------------------------------------
            if document_id:
                doc = get_document_by_id(document_id)
                if doc is None:
                    logger.error(
                        "job=%s document_not_found document_id=%s",
                        JOB_NAME, document_id,
                    )
                    return 2
                results = [index_document(doc)]

            # ------------------------------------------------------------------
            # Polling mode — process all NEW documents
            # ------------------------------------------------------------------
            else:
                results = run_pending()

        except ImpalaClientError as exc:
            log_job_result(
                logger, JOB_NAME, "ERROR",
                input_count=0, output_count=0,
                duration_seconds=timer["elapsed"], error=exc,
            )
            return 2
        except Exception as exc:
            log_job_result(
                logger, JOB_NAME, "ERROR",
                input_count=0, output_count=0,
                duration_seconds=timer["elapsed"], error=exc,
            )
            return 2

    # ------------------------------------------------------------------
    # Summarise
    # ------------------------------------------------------------------
    if not results:
        logger.info("job=%s no_new_documents_found", JOB_NAME)
        log_job_result(
            logger, JOB_NAME, "SUCCESS",
            input_count=0, output_count=0,
            duration_seconds=timer["elapsed"],
        )
        return 0

    indexed = [r for r in results if r.status == "INDEXED"]
    errored = [r for r in results if r.status == "ERROR"]
    total_chunks = sum(r.chunks_indexed for r in indexed)

    for r in errored:
        logger.error(
            "job=%s document_error document_id=%s name=%s error=%s",
            JOB_NAME, r.document_id, r.document_name, r.error_message,
        )

    overall_status = "SUCCESS" if not errored else "ERROR"
    log_job_result(
        logger, JOB_NAME, overall_status,
        input_count=len(results),
        output_count=total_chunks,
        duration_seconds=timer["elapsed"],
    )

    logger.info(
        "job=%s summary indexed=%d errored=%d total_chunks=%d",
        JOB_NAME, len(indexed), len(errored), total_chunks,
    )

    return 0 if not errored else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PDF Indexing Job — poll and index NEW PDF documents"
    )
    parser.add_argument(
        "--document-id",
        default=None,
        metavar="UUID",
        help=(
            "Process a specific document by its document_id. "
            "Default: process all documents with status=NEW."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Log NEW documents without processing them. No writes to Impala or Qdrant.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = _parse_args()
        sys.exit(main(
            document_id=args.document_id,
            dry_run=args.dry_run,
        ))
    except Exception as exc:
        logger.error("job=%s fatal_error=%s", JOB_NAME, exc, exc_info=True)
        sys.exit(2)
