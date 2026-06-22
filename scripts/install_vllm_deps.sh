#!/usr/bin/env bash
# =============================================================================
# Pre-install vLLM dependencies into /home/cdsw/.vllm_deps
#
# Run this ONCE in a Workbench session BEFORE deploying the LLM Application.
# Installing inside the Application itself causes OOM (exit 137) because the
# Application runtime RAM is limited.
#
# Usage:
#   bash scripts/install_vllm_deps.sh
#
# After this completes, deploy the LLM Application (see docs/CAI_DEPLOYMENT_GUIDE.md).
# =============================================================================

set -euo pipefail

DEPS_DIR="/home/cdsw/.vllm_deps"
VLLM_VERSION="0.7.3"
TORCH_VERSION="2.5.1"
TRANSFORMERS_VERSION="4.51.3"

echo "============================================================"
echo "BPJSTK — Pre-installing vLLM dependencies"
echo "Target dir: ${DEPS_DIR}"
echo "vLLM:        ${VLLM_VERSION}"
echo "torch:       ${TORCH_VERSION}"
echo "transformers: ${TRANSFORMERS_VERSION}"
echo "============================================================"
echo "Estimated time: 10–20 minutes depending on network speed."
echo ""

mkdir -p "${DEPS_DIR}"

PIP_USER=0 pip install \
    --target "${DEPS_DIR}" \
    "vllm==${VLLM_VERSION}" \
    "torch==${TORCH_VERSION}" \
    "transformers==${TRANSFORMERS_VERSION}" \
    "tokenizers>=0.19.0,<0.22" \
    "accelerate>=0.34.0" \
    "huggingface_hub>=0.24.0" \
    -q

echo ""
echo "============================================================"
echo "Verifying installation ..."
echo "============================================================"

python3 - <<'EOF'
import sys
sys.path.insert(0, "/home/cdsw/.vllm_deps")

errors = []

try:
    import vllm
    print(f"  vLLM:         {vllm.__version__}  OK")
except Exception as e:
    errors.append(f"vLLM: {e}")

try:
    import torch
    print(f"  torch:        {torch.__version__}  OK")
    if torch.cuda.is_available():
        print(f"  CUDA:         {torch.version.cuda}  OK")
        print(f"  GPU:          {torch.cuda.get_device_name(0)}  OK")
    else:
        print("  CUDA:         not available (expected in CPU session)")
except Exception as e:
    errors.append(f"torch: {e}")

try:
    import transformers
    print(f"  transformers: {transformers.__version__}  OK")
except Exception as e:
    errors.append(f"transformers: {e}")

if errors:
    print("\nERRORS:")
    for err in errors:
        print(f"  ✗ {err}")
    sys.exit(1)
else:
    print("\nAll dependencies verified successfully.")
EOF

echo ""
echo "============================================================"
echo "Done. vLLM deps installed at: ${DEPS_DIR}"
echo ""
echo "Next steps:"
echo "  1. python3 scripts/download_model.py   (if not done yet)"
echo "  2. Deploy LLM Application via CAI UI"
echo "     Script: bpjstk/llm_entry.py"
echo "     GPU:    1x (min 22 GB VRAM)"
echo "     RAM:    16 GiB"
echo "============================================================"
