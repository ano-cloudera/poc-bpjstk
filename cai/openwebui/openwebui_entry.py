"""
CAI Application entry point — Open WebUI.

This script installs Open WebUI via pip and launches it as the user-facing
chat interface. Users interact with the BPJSTK PoC through this UI; Open WebUI
calls the Tool Server (tool_server_entry.py) to run Forecast, RAG, and Combined
tools.

Required env vars (set in CAI Application > Environment Variables):
  TOOL_SERVER_BASE_URL   Full URL of the Tool Server Application, e.g.:
                         https://<tool-server-subdomain>.<cai-domain>
                         Used when registering the Tool Server as an OpenAPI tool.
  CDSW_APP_PORT / PORT   Port assigned by CAI (auto-detected).

Optional env vars:
  WEBUI_SECRET_KEY       Secret key for session signing (generate a random string).
  WEBUI_AUTH             Set to "False" to disable login for internal demos.
  DEFAULT_MODELS         Comma-separated default LLM model names shown in the UI.
  OPENAI_API_BASE_URL    OpenAI-compatible API base if using an external LLM.
  OPENAI_API_KEY         API key for the above.

CAI Application form:
  Name:          bpjstk-openwebui
  Script:        bpjstk/cai/openwebui/openwebui_entry.py
  Engine Kernel: Python 3.11
  vCPU / RAM:    2 vCPU / 4 GiB
  GPU:           None
  Unauthenticated Access: ☑

Notes:
  - Open WebUI (~300 MB) is installed on first start; subsequent starts are fast.
  - Data (chats, users, settings) is stored in WEBUI_DATA_DIR which defaults to
    /home/cdsw/.open_webui — persists across Application restarts.
  - After Open WebUI starts, register the Tool Server:
      Admin Panel → Settings → Tools → Add Tool Server
      URL: <TOOL_SERVER_BASE_URL>/openapi.json
"""

import logging
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path


_OPENWEBUI_VERSION = "0.6.5"
_WEBUI_DATA_DIR = "/home/cdsw/.open_webui"


def resolve_port() -> int:
    raw = os.getenv("CDSW_APP_PORT") or os.getenv("PORT") or "8080"
    try:
        return int(raw)
    except ValueError:
        return 8080


def ensure_openwebui(env: dict) -> None:
    try:
        installed = metadata.version("open-webui")
        logging.info("open-webui %s already installed.", installed)
        return
    except metadata.PackageNotFoundError:
        pass

    logging.info("Installing open-webui %s (this may take 3–5 minutes) ...", _OPENWEBUI_VERSION)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", f"open-webui=={_OPENWEBUI_VERSION}", "-q"],
        env=env,
        check=True,
    )
    logging.info("open-webui installed.")


def _log_frontend_diagnostics() -> None:
    """Log whether the built SPA frontend is present in the installed package.

    Open WebUI mounts its static frontend at "/" only if it finds the built
    `build/` directory next to the `open_webui` package; if missing, FastAPI
    falls through to the default 404 handler for "/" while API routes (which
    are registered explicitly) keep working — exactly the symptom of API
    endpoints returning valid JSON while "/" returns {"detail":"Not Found"}.
    """
    try:
        import open_webui
        pkg_dir = Path(open_webui.__file__).parent
        logging.info("open_webui package dir: %s", pkg_dir)
        frontend_dir = pkg_dir / "frontend"
        build_dir = pkg_dir / "build"
        for candidate in (frontend_dir, build_dir):
            exists = candidate.exists()
            logging.info("Frontend candidate %s: %s", candidate, "FOUND" if exists else "MISSING")
        if not frontend_dir.exists() and not build_dir.exists():
            logging.error(
                "No built frontend directory found under %s. "
                "The open-webui wheel for this version may be missing the "
                "bundled SPA build — '/' will 404 while API routes keep working. "
                "Try: pip install --force-reinstall --no-cache-dir open-webui==%s",
                pkg_dir, _OPENWEBUI_VERSION,
            )
    except Exception as e:
        logging.warning("Frontend diagnostics failed: %s", e)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Starting BPJSTK Open WebUI Application")
    logging.info("Working directory: %s", Path.cwd())

    port = resolve_port()
    tool_server_url = os.getenv("TOOL_SERVER_BASE_URL", "")

    logging.info("Port: %s", port)
    if tool_server_url:
        logging.info("Tool Server URL: %s", tool_server_url)
    else:
        logging.warning(
            "TOOL_SERVER_BASE_URL is not set. "
            "Register the Tool Server manually in Open WebUI Admin Panel after startup."
        )

    env = os.environ.copy()
    env.setdefault("DATA_DIR", _WEBUI_DATA_DIR)
    env.setdefault("WEBUI_AUTH", "False")  # disable login for internal PoC demo
    env.setdefault("WEBUI_SECRET_KEY", "bpjstk-poc-secret-change-in-production")

    Path(_WEBUI_DATA_DIR).mkdir(parents=True, exist_ok=True)

    ensure_openwebui(env)
    _log_frontend_diagnostics()

    cmd = [
        sys.executable, "-m", "uvicorn",
        "open_webui.main:app",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-level", "info",
        "--forwarded-allow-ips", "*",
    ]

    logging.info("Launching Open WebUI: %s", " ".join(cmd))
    process = subprocess.Popen(cmd, env=env)
    process.wait()

    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
