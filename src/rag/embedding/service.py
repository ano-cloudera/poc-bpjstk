"""
RAG Embedding Service — SK-RAG5

Generates dense vector embeddings for a list of text strings.

Provider selection (in order of precedence):
  1. Remote GPU endpoint   — when EMBEDDING_ENDPOINT_URL is configured.
                             POST {url}/embed  {"texts": [...]} -> {"embeddings": [[...]]}
  2. sentence-transformers — local CPU model; used when endpoint is absent
                             and the library is installed.
  3. Placeholder           — deterministic pseudo-random unit vectors derived
                             from text hashing. Dimensionality matches
                             QDRANT_VECTOR_DIM from settings. Used for PoC
                             smoke-testing when neither endpoint nor
                             sentence-transformers is available.

The caller always receives List[List[float]] regardless of which provider
is used. The dimensionality is always settings.qdrant_vector_dim.

Resource:
  - Provider 1: GPU on the remote endpoint; this process is CPU-only.
  - Provider 2: CPU-only (rules.md R8).
  - Provider 3: CPU-only.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any

import httpx

from src.common.logging import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)

# Batch size for remote endpoint calls — avoids oversized HTTP payloads.
_REMOTE_BATCH = 32
# Local sentence-transformers model name (CPU, multilingual, 768-dim).
_LOCAL_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Module-level cache so the local model is loaded once.
_local_model: Any = None


def embed(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of text strings.

    Args:
        texts: Non-empty list of strings to embed.

    Returns:
        List of float vectors, one per input string, each of length
        settings.qdrant_vector_dim.

    Raises:
        ValueError: if texts is empty.
        httpx.HTTPError: if the remote endpoint returns a non-2xx response
                         and the local fallback is also unavailable.
    """
    if not texts:
        raise ValueError("texts must be a non-empty list.")

    s = get_settings()

    if s.embedding_endpoint_url:
        return _embed_remote(texts, s.embedding_endpoint_url, s.embedding_endpoint_api_key, s.qdrant_vector_dim)

    try:
        return _embed_local(texts, s.qdrant_vector_dim)
    except ImportError:
        logger.warning(
            "embedding sentence-transformers not installed and no endpoint configured; "
            "using placeholder embeddings. Install sentence-transformers for real vectors."
        )
        return _embed_placeholder(texts, s.qdrant_vector_dim)


# ---------------------------------------------------------------------------
# Provider 1: remote GPU endpoint
# ---------------------------------------------------------------------------

def _embed_remote(
    texts: list[str],
    url: str,
    api_key: str,
    dim: int,
) -> list[list[float]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    results: list[list[float]] = []
    for batch_start in range(0, len(texts), _REMOTE_BATCH):
        batch = texts[batch_start : batch_start + _REMOTE_BATCH]
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{url.rstrip('/')}/embed",
                json={"texts": batch},
                headers=headers,
            )
            resp.raise_for_status()

        data = resp.json()
        if "embeddings" not in data:
            raise ValueError(
                f"Remote embedding endpoint returned unexpected response: {list(data.keys())}"
            )
        batch_vecs: list[list[float]] = data["embeddings"]
        if len(batch_vecs) != len(batch):
            raise ValueError(
                f"Embedding count mismatch: sent {len(batch)} texts, "
                f"got {len(batch_vecs)} vectors."
            )
        results.extend(batch_vecs)

    logger.debug("embedding remote texts=%d dim=%d", len(texts), dim)
    return results


# ---------------------------------------------------------------------------
# Provider 2: local sentence-transformers (CPU)
# ---------------------------------------------------------------------------

def _embed_local(texts: list[str], dim: int) -> list[list[float]]:
    global _local_model
    from sentence_transformers import SentenceTransformer  # raises ImportError if absent

    if _local_model is None:
        logger.info("embedding loading local model model=%s", _LOCAL_MODEL_NAME)
        _local_model = SentenceTransformer(_LOCAL_MODEL_NAME)

    vecs = _local_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    logger.debug("embedding local texts=%d dim=%d", len(texts), vecs.shape[1])
    return [v.tolist() for v in vecs]


# ---------------------------------------------------------------------------
# Provider 3: placeholder (deterministic, unit-length)
# ---------------------------------------------------------------------------

def _embed_placeholder(texts: list[str], dim: int) -> list[list[float]]:
    """
    Generate a deterministic pseudo-random unit vector per text by hashing.

    The same input text always produces the same vector (reproducible), so
    Qdrant search results are consistent across runs during PoC testing.
    Vectors are NOT semantically meaningful — replace with a real provider
    before any evaluation of retrieval quality.
    """
    results: list[list[float]] = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        # Repeat/tile the digest to fill dim floats
        raw_bytes = (digest * ((dim * 4 // len(digest)) + 1))[: dim * 4]
        floats = list(struct.unpack(f"{dim}f", raw_bytes))
        # Normalise to unit length
        norm = math.sqrt(sum(v * v for v in floats)) or 1.0
        results.append([v / norm for v in floats])

    logger.debug("embedding placeholder texts=%d dim=%d", len(texts), dim)
    return results
