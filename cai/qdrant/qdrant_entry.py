"""
CAI Application entry point — Qdrant Vector Store.

This script launches a Qdrant vector database server inside a CAI Application.
Qdrant is the only vector store used in this PoC (rules.md R5).

Required env vars (set in CAI Application > Environment Variables):
  QDRANT_STORAGE_PATH   Persistent storage path for Qdrant data
                        (default: /home/cdsw/qdrant_storage)
  QDRANT_HTTP_PORT      HTTP API port (default: 6333; overridden by CDSW_APP_PORT)
  CDSW_APP_PORT / PORT  Port assigned by CAI (auto-detected; takes precedence)

CAI Application form:
  Name:          bpjstk-qdrant
  Script:        bpjstk/cai/qdrant/qdrant_entry.py
  Engine Kernel: Python 3.10 or 3.11
  vCPU / RAM:    2 vCPU / 4 GiB
  GPU:           None
  Unauthenticated Access: ☑ (internal to project — restrict at network layer)

Notes:
  - Qdrant binary is downloaded on first start (~50 MB). Subsequent starts are fast.
  - QDRANT_STORAGE_PATH should be a persistent path inside the CAI session home
    (/home/cdsw/...) to survive Application restarts.
  - The Tool Server (tool_server_entry.py) must point QDRANT_URL at this
    Application's URL: https://<qdrant-app-subdomain>.<cai-domain>
"""

import logging
import os
import platform
import shutil
import stat
import subprocess
import sys
import urllib.request
from pathlib import Path


_QDRANT_VERSION = "v1.9.4"
_QDRANT_BIN_PATH = Path("/home/cdsw/.qdrant/qdrant")

# Download URL for the Linux x86_64 pre-built binary (the standard CAI runtime).
_QDRANT_DOWNLOAD_URL = (
    f"https://github.com/qdrant/qdrant/releases/download/{_QDRANT_VERSION}"
    f"/qdrant-x86_64-unknown-linux-musl.tar.gz"
)


def resolve_port() -> int:
    raw = os.getenv("CDSW_APP_PORT") or os.getenv("PORT") or os.getenv("QDRANT_HTTP_PORT") or "6333"
    try:
        return int(raw)
    except ValueError:
        return 6333


def ensure_qdrant_binary() -> Path:
    """Download the Qdrant binary if not already present."""
    if _QDRANT_BIN_PATH.exists():
        logging.info("Qdrant binary already present at %s", _QDRANT_BIN_PATH)
        return _QDRANT_BIN_PATH

    _QDRANT_BIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    archive_path = _QDRANT_BIN_PATH.parent / "qdrant.tar.gz"
    logging.info("Downloading Qdrant %s ...", _QDRANT_VERSION)
    logging.info("URL: %s", _QDRANT_DOWNLOAD_URL)

    urllib.request.urlretrieve(_QDRANT_DOWNLOAD_URL, str(archive_path))
    logging.info("Download complete. Extracting ...")

    subprocess.run(
        ["tar", "-xzf", str(archive_path), "-C", str(_QDRANT_BIN_PATH.parent)],
        check=True,
    )
    archive_path.unlink(missing_ok=True)

    # Make executable
    current_mode = _QDRANT_BIN_PATH.stat().st_mode
    _QDRANT_BIN_PATH.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    logging.info("Qdrant binary ready at %s", _QDRANT_BIN_PATH)
    return _QDRANT_BIN_PATH


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Starting BPJSTK Qdrant Application")
    logging.info("Platform: %s %s", platform.system(), platform.machine())

    port = resolve_port()
    storage_path = os.getenv("QDRANT_STORAGE_PATH", "/home/cdsw/qdrant_storage")

    logging.info("Port: %s", port)
    logging.info("Storage path: %s", storage_path)

    Path(storage_path).mkdir(parents=True, exist_ok=True)

    qdrant_bin = ensure_qdrant_binary()

    env = os.environ.copy()

    cmd = [
        str(qdrant_bin),
        "--uri", f"http://0.0.0.0:{port}",
    ]

    logging.info("Launching Qdrant: %s", " ".join(cmd))
    logging.info(
        "Qdrant will store vectors at: %s", storage_path
    )

    process = subprocess.Popen(
        cmd,
        env={
            **env,
            "QDRANT__STORAGE__STORAGE_PATH": storage_path,
            "QDRANT__SERVICE__HTTP_PORT": str(port),
            "QDRANT__SERVICE__GRPC_PORT": "6334",
            "QDRANT__LOG_LEVEL": "INFO",
        },
    )
    process.wait()

    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
