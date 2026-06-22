"""
Download LLM and embedding models to HuggingFace cache before deploying CAI Applications.

Run this ONCE in a Workbench session (CPU, no GPU required) before deploying
any Application. Models are cached in /home/cdsw/.cache/huggingface/hub/
which persists across session restarts.

All models below are PUBLIC — no HuggingFace token required.

Usage:
    python3 scripts/download_model.py                   # download all (recommended)
    python3 scripts/download_model.py --model llm-14b   # Qwen3-14B only
    python3 scripts/download_model.py --model llm-32b   # Qwen3-32B only
    python3 scripts/download_model.py --model embedding  # bge-m3 only
    python3 scripts/download_model.py --model llm-all   # both LLMs only

Models downloaded (default --model all):
    LLM 14B:   Qwen/Qwen3-14B          (~9 GB)   — fast, good for dev/testing
    LLM 32B:   Qwen/Qwen3-32B          (~20 GB)  — best quality, use for demo
    Embedding: BAAI/bge-m3             (~2.3 GB) — multilingual, Bahasa Indonesia excellent

Total disk: ~31 GB

Switching models at runtime:
    Set QWEN_MODEL env var in the LLM Application to choose which model to serve.
    No code change needed — both models are pre-cached and ready.

Estimated download time (depends on network speed):
    100 Mbps: ~45–60 minutes
    1 Gbps:   ~5–8 minutes
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry
# All models here are public — no HF token required
# ---------------------------------------------------------------------------

MODELS = {
    "llm-14b": {
        "label": "LLM 14B (Qwen3-14B)",
        "model_id": "Qwen/Qwen3-14B",
        "size": "~9 GB",
        "vram": "~12 GB",
        "use_case": "Development, testing, fast iteration",
    },
    "llm-32b": {
        "label": "LLM 32B (Qwen3-32B)",
        "model_id": "Qwen/Qwen3-32B",
        "size": "~20 GB",
        "vram": "~24 GB",
        "use_case": "Demo to stakeholders, production-quality answers",
    },
    "embedding": {
        "label": "Embedding (BAAI/bge-m3)",
        "model_id": "BAAI/bge-m3",
        "size": "~2.3 GB",
        "vram": "CPU",
        "use_case": "Multilingual semantic search, Bahasa Indonesia + English",
    },
}

# Group aliases
MODEL_GROUPS = {
    "all": ["llm-14b", "llm-32b", "embedding"],
    "llm-all": ["llm-14b", "llm-32b"],
    "llm-14b": ["llm-14b"],
    "llm-32b": ["llm-32b"],
    "embedding": ["embedding"],
}

HF_CACHE_DIR = Path(os.getenv("HF_HOME", "/home/cdsw/.cache/huggingface/hub"))
HF_TOKEN = os.getenv("HUGGING_FACE_HUB_TOKEN", "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_huggingface_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        logger.info("Installing huggingface_hub ...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"],
            check=True,
        )


def download_model(key: str) -> tuple[bool, str]:
    """Download a single model. Returns (success, path_or_error)."""
    from huggingface_hub import snapshot_download

    info = MODELS[key]
    model_id = info["model_id"]
    label = info["label"]
    size = info["size"]

    logger.info("")
    logger.info("=" * 60)
    logger.info("Downloading: %s", label)
    logger.info("  Model ID:  %s", model_id)
    logger.info("  Size:      %s", size)
    logger.info("  VRAM:      %s", info["vram"])
    logger.info("  Cache:     %s", HF_CACHE_DIR)
    logger.info("=" * 60)

    kwargs = {
        "repo_id": model_id,
        "cache_dir": str(HF_CACHE_DIR),
        "local_files_only": False,
    }
    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN
        logger.info("Using HUGGING_FACE_HUB_TOKEN")
    else:
        logger.info("No HF token — OK, all models are public")

    try:
        local_path = snapshot_download(**kwargs)
        size_gb = sum(
            f.stat().st_size for f in Path(local_path).rglob("*") if f.is_file()
        ) / 1e9
        logger.info("Download complete: %.2f GB at %s", size_gb, local_path)
        return True, local_path
    except Exception as exc:
        if "gated" in str(exc).lower() or "401" in str(exc):
            logger.error(
                "Model %s is gated — set HUGGING_FACE_HUB_TOKEN and request access "
                "at https://huggingface.co/%s", model_id, model_id,
            )
        else:
            logger.error("Download failed: %s", exc)
        return False, str(exc)


def print_summary(results: dict) -> None:
    logger.info("")
    logger.info("=" * 60)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("=" * 60)

    total_gb = 0.0
    all_ok = True

    for key, (success, path_or_err) in results.items():
        info = MODELS[key]
        if success:
            size_gb = sum(
                f.stat().st_size for f in Path(path_or_err).rglob("*") if f.is_file()
            ) / 1e9
            total_gb += size_gb
            logger.info("  ✓  %-30s  %.1f GB", info["label"], size_gb)
        else:
            all_ok = False
            logger.error("  ✗  %-30s  FAILED: %s", info["label"], path_or_err)

    if total_gb > 0:
        logger.info("  " + "-" * 50)
        logger.info("  Total cached: %.1f GB at %s", total_gb, HF_CACHE_DIR)

    logger.info("=" * 60)

    if all_ok:
        logger.info("")
        logger.info("All models ready. Next steps:")
        logger.info("  1. bash scripts/install_vllm_deps.sh")
        logger.info("  2. Deploy LLM Application in CAI:")
        logger.info("     - For dev/testing:  set QWEN_MODEL=Qwen/Qwen3-14B")
        logger.info("     - For demo:         set QWEN_MODEL=Qwen/Qwen3-32B")
        logger.info("     Switch anytime by changing QWEN_MODEL env var and restarting.")
    else:
        logger.error("Some downloads failed. Check errors above and retry.")


def print_model_list() -> None:
    logger.info("Available models:")
    for key, info in MODELS.items():
        logger.info(
            "  --model %-12s  %-30s  %s  VRAM: %s",
            key, info["label"], info["size"], info["vram"],
        )
    logger.info("  --model %-12s  Both LLMs (14B + 32B)", "llm-all")
    logger.info("  --model %-12s  All models (default)", "all")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download models for BPJSTK CAI deployment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 scripts/download_model.py                   download all models (~31 GB)
  python3 scripts/download_model.py --model llm-14b   Qwen3-14B only (~9 GB)
  python3 scripts/download_model.py --model llm-32b   Qwen3-32B only (~20 GB)
  python3 scripts/download_model.py --model llm-all   both LLMs only (~29 GB)
  python3 scripts/download_model.py --model embedding bge-m3 only (~2.3 GB)
  python3 scripts/download_model.py --list            show all available models
        """,
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_GROUPS.keys()),
        default="all",
        help="Which model(s) to download (default: all)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available models and exit",
    )
    args = parser.parse_args()

    if args.list:
        print_model_list()
        return

    ensure_huggingface_hub()
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    keys_to_download = MODEL_GROUPS[args.model]
    total_size = " + ".join(MODELS[k]["size"] for k in keys_to_download)

    logger.info("BPJSTK — Model Download")
    logger.info("Models to download: %s", ", ".join(MODELS[k]["label"] for k in keys_to_download))
    logger.info("Estimated total size: %s", total_size)
    logger.info("Cache dir: %s", HF_CACHE_DIR)

    results = {}
    for key in keys_to_download:
        success, path_or_err = download_model(key)
        results[key] = (success, path_or_err)

    print_summary(results)

    if any(not v[0] for v in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
