"""
CAI Application entry point — LLM Inference Server (Qwen via vLLM).

Serves Qwen2.5 as an OpenAI-compatible inference endpoint. Used by:
  - Tool Server (answer generation for RAG and Combined tools)
  - Open WebUI (chat completion for direct LLM conversation)
  - Orchestrator (intent classification)

Required env vars (set in CAI Application > Environment Variables):
  QWEN_MODEL                   HuggingFace model ID
                               (default: Qwen/Qwen2.5-14B-Instruct-AWQ)
  QWEN_API_KEY                 Internal API key — must match LLM_ENDPOINT_API_KEY
                               in Tool Server env vars
  QWEN_MAX_MODEL_LEN           Max context tokens (default: 4096)
  QWEN_GPU_MEMORY_UTILIZATION  Fraction of GPU VRAM to use (default: 0.90)
  QWEN_TENSOR_PARALLEL_SIZE    Number of GPUs — keep at 1 in CAI (default: 1)
  CDSW_APP_PORT / PORT         Port assigned by CAI (auto-detected)

CAI Application form:
  Name:          bpjstk-llm
  Script:        bpjstk/cai/llm/llm_entry.py
  Engine Kernel: Python 3.10 or 3.11 (GPU runtime)
  vCPU / RAM:    4 vCPU / 16 GiB
  GPU:           1x NVIDIA L40S (or equivalent ≥22 GB VRAM)
  Unauthenticated Access: ☑

Pre-requisites (run ONCE in a Workbench session before deploying):
  1. python3 scripts/download_model.py        — download model to HF cache
  2. bash scripts/install_vllm_deps.sh        — pre-install vLLM to /home/cdsw/.vllm_deps

Notes:
  - vLLM + torch cannot be installed inside the Application at startup (OOM/exit 137).
    They MUST be pre-installed to /home/cdsw/.vllm_deps via scripts/install_vllm_deps.sh.
  - VLLM_USE_FLASHINFER_SAMPLER is set to 0 automatically (nvcc not available in CAI).
  - After deploy, copy the Application URL and set:
      LLM_ENDPOINT_URL     = https://<bpjstk-llm-url>/v1/chat/completions
      LLM_ENDPOINT_API_KEY = <QWEN_API_KEY value>
    in the Tool Server Application environment variables, then restart Tool Server.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path


_DEPS_DIR = Path("/home/cdsw/.vllm_deps")

_PINNED_VLLM = (0, 7, 3)
_PINNED_TRANSFORMERS_MIN = (4, 47, 0)
_PINNED_TRANSFORMERS_MAX = (5, 0, 0)


def resolve_port() -> int:
    raw = os.getenv("CDSW_APP_PORT") or os.getenv("PORT") or "8000"
    try:
        return int(raw)
    except ValueError:
        return 8000


def _parse_version(v: str) -> tuple:
    parts = v.split(".")
    result = []
    for p in parts[:3]:
        try:
            result.append(int(p.split("post")[0].split("rc")[0].split("a")[0]))
        except ValueError:
            result.append(0)
    return tuple(result)


def _dep_version(pkg: str) -> tuple:
    try:
        sys.path.insert(0, str(_DEPS_DIR))
        import importlib.metadata
        ver = importlib.metadata.version(pkg)
        return _parse_version(ver)
    except Exception:
        return (0, 0, 0)
    finally:
        if str(_DEPS_DIR) in sys.path:
            sys.path.remove(str(_DEPS_DIR))


def _log_gpu_diagnostics() -> None:
    """Log GPU visibility/capability info to help diagnose Application-only CUDA failures."""
    for var in (
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
    ):
        logging.info("%s=%s", var, os.getenv(var, "<unset>"))

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0:
            logging.info("nvidia-smi: %s", result.stdout.strip())
        else:
            logging.warning("nvidia-smi exited %d: %s", result.returncode, result.stderr.strip())
    except FileNotFoundError:
        logging.warning("nvidia-smi not found in container — GPU likely not attached at driver level.")
    except Exception as e:
        logging.warning("nvidia-smi check failed: %s", e)

    try:
        sys.path.insert(0, str(_DEPS_DIR))
        import torch
        logging.info(
            "torch=%s built_for_cuda=%s cuda_available=%s",
            torch.__version__, torch.version.cuda, torch.cuda.is_available(),
        )
        if torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                logging.info("cuda.mem_get_info OK: free=%d total=%d", free, total)
            except Exception as e:
                logging.error("cuda.mem_get_info FAILED: %s", e)
    except Exception as e:
        logging.warning("torch GPU probe failed: %s", e)
    finally:
        if str(_DEPS_DIR) in sys.path:
            sys.path.remove(str(_DEPS_DIR))


def ensure_deps() -> None:
    vllm_ver = _dep_version("vllm")
    tr_ver = _dep_version("transformers")

    vllm_ok = vllm_ver >= _PINNED_VLLM
    tr_ok = _PINNED_TRANSFORMERS_MIN <= tr_ver < _PINNED_TRANSFORMERS_MAX

    logging.info(
        "vLLM in deps: %s — %s",
        ".".join(map(str, vllm_ver)), "OK" if vllm_ok else "MISSING/OUTDATED",
    )
    logging.info(
        "transformers in deps: %s — %s",
        ".".join(map(str, tr_ver)), "OK" if tr_ok else "MISSING/WRONG VERSION",
    )

    if vllm_ok and tr_ok:
        logging.info("All pinned deps present in %s.", _DEPS_DIR)
        return

    raise SystemExit(
        f"\n\n*** DEPS NOT READY in {_DEPS_DIR} ***\n"
        "vLLM + transformers must be pre-installed in a Workbench session.\n\n"
        "Run in a Workbench terminal:\n\n"
        "  bash bpjstk/scripts/install_vllm_deps.sh\n\n"
        "Then restart this Application.\n"
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Starting BPJSTK LLM Application (Qwen via vLLM)")
    logging.info("Working directory: %s", Path.cwd())

    port = resolve_port()
    model = os.getenv("QWEN_MODEL", "Qwen/Qwen3-14B")
    api_key = os.getenv("QWEN_API_KEY", "local-dev-token")
    max_model_len = os.getenv("QWEN_MAX_MODEL_LEN", "8192")
    gpu_mem = os.getenv("QWEN_GPU_MEMORY_UTILIZATION", "0.90")
    tensor_parallel = os.getenv("QWEN_TENSOR_PARALLEL_SIZE", "1")

    logging.info("Model:                    %s", model)
    logging.info("Port:                     %d", port)
    logging.info("Max model len:            %s tokens", max_model_len)
    logging.info("GPU memory utilization:   %s", gpu_mem)
    logging.info("Tensor parallel size:     %s", tensor_parallel)

    _log_gpu_diagnostics()
    ensure_deps()

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "auto",
        "--gpu-memory-utilization", gpu_mem,
        "--max-model-len", max_model_len,
        "--tensor-parallel-size", tensor_parallel,
        "--served-model-name", model,
        "--api-key", api_key,
        "--trust-remote-code",
        "--enforce-eager",
    ]

    env = os.environ.copy()
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env["PYTHONWARNINGS"] = "ignore::DeprecationWarning,ignore::UserWarning"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_DEPS_DIR}:{existing}" if existing else str(_DEPS_DIR)

    logging.info("Launching: %s", " ".join(cmd))
    logging.info("PYTHONPATH: %s", env["PYTHONPATH"])

    process = subprocess.Popen(cmd, env=env)
    process.wait()

    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
