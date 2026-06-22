"""
CAI Application entry point — BPJSTK Tool Server.

This is the Application script set in the CAI "Script" field when creating
the Tool Server Application. It installs dependencies, wires PYTHONPATH, and
launches the FastAPI Tool Server via uvicorn.

Required env vars (set in CAI Application > Environment Variables):
  IMPALA_HOST            Impala coordinator hostname
  IMPALA_PORT            Impala HiveServer2 port (default: 21050)
  IMPALA_USER            Impala login username
  IMPALA_PASSWORD        Impala password (LDAP auth)
  IMPALA_AUTH_MODE       ldap | kerberos | plain (default: ldap)
  IMPALA_DATABASE        Default database (default: default)
  QDRANT_URL             Qdrant HTTP base URL (default: http://localhost:6333)
  QDRANT_COLLECTION      Qdrant collection name (default: regulation_chunks)
  ML_FORECAST_ENDPOINT_URL   ML Model Deployment endpoint URL (optional)
  ML_FORECAST_ENDPOINT_API_KEY
  LLM_ENDPOINT_URL       LLM Model Deployment endpoint URL (optional)
  LLM_ENDPOINT_API_KEY
  EMBEDDING_ENDPOINT_URL GPU embedding endpoint URL (empty = local CPU fallback)
  EMBEDDING_ENDPOINT_API_KEY
  FILE_STORAGE_PATH      Root path for PDF storage (default: /data/pdf_storage)
  CDSW_APP_PORT / PORT   Port assigned by CAI (auto-detected)

CAI Application form:
  Name:          bpjstk-tool-server
  Script:        bpjstk/cai/tool_server/tool_server_entry.py
  Engine Kernel: Python 3.10 or 3.11
  vCPU / RAM:    2 vCPU / 4 GiB
  GPU:           None
  Unauthenticated Access: ☑
"""

import logging
import os
import subprocess
import sys
from pathlib import Path


_REQUIRED_PACKAGES = ["fastapi", "uvicorn", "impyla", "httpx", "pydantic", "pydantic_settings"]


def resolve_port() -> int:
    raw = os.getenv("CDSW_APP_PORT") or os.getenv("PORT") or "8000"
    try:
        return int(raw)
    except ValueError:
        return 8000


def resolve_project_root() -> Path:
    """Locate the bpjstk project root (the directory that contains src/)."""
    # When the CAI Script field points directly to this file, __file__ is reliable.
    try:
        here = Path(__file__).resolve().parent
        if (here / "src").exists():
            return here
    except NameError:
        pass

    cwd = Path.cwd()
    candidates = [
        cwd / "bpjstk",
        cwd,
    ]
    try:
        for entry in sorted(cwd.iterdir()):
            if entry.is_dir():
                candidates.append(entry)
    except Exception:
        pass

    for c in candidates:
        if (c / "src" / "apps" / "tool_server" / "main.py").exists():
            logging.info("  %s -> found src/apps/tool_server/main.py", c)
            return c

    logging.warning("Could not locate project root with src/. cwd=%s", cwd)
    return cwd


def _missing_packages() -> list[str]:
    from importlib import metadata
    missing = []
    for pkg in _REQUIRED_PACKAGES:
        try:
            metadata.version(pkg)
        except metadata.PackageNotFoundError:
            missing.append(pkg)
    return missing


def ensure_dependencies(project_root: Path, env: dict) -> None:
    missing = _missing_packages()
    if not missing:
        logging.info("All required packages present.")
        return

    req_file = project_root / "requirements.txt"
    if not req_file.exists():
        raise SystemExit(
            f"Missing packages {missing} and requirements.txt not found at {req_file}."
        )

    logging.warning("Missing packages: %s — installing from requirements.txt ...", missing)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file), "-q"],
        cwd=str(project_root),
        env=env,
        check=True,
    )
    logging.info("Dependencies installed.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Starting BPJSTK Tool Server")
    logging.info("Working directory: %s", Path.cwd())

    project_root = resolve_project_root()
    port = resolve_port()

    logging.info("Resolved project root: %s", project_root)
    logging.info("Port: %s", port)

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{project_root}:{existing_pythonpath}" if existing_pythonpath else str(project_root)
    )

    ensure_dependencies(project_root, env)

    cmd = [
        sys.executable, "-m", "uvicorn",
        "src.apps.tool_server.main:app",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-level", "info",
    ]

    logging.info("Launching Tool Server: %s", " ".join(cmd))
    process = subprocess.Popen(cmd, cwd=str(project_root), env=env)
    process.wait()

    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
