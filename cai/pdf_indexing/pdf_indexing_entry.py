"""
CAI Application entry point — PDF Indexing Service.

Exposes two capabilities via a minimal HTTP server:
  1. POST /upload      — Customer uploads a PDF; file is saved and registered
                         in rag_meta.pdf_document_registry with status=NEW.
                         The indexing loop picks it up automatically.
  2. GET  /health      — Health probe used by CAI to mark the Application Running.

Background indexing loop:
  Polls rag_meta.pdf_document_registry for status=NEW every POLL_INTERVAL_SECONDS,
  runs the full indexing pipeline (parse → chunk → embed → upsert Qdrant), and
  updates status to INDEXED or ERROR.

Required env vars (set in CAI Application > Environment Variables):
  IMPALA_HOST            Impala coordinator hostname
  IMPALA_PORT            Impala HiveServer2 port (default: 21050)
  IMPALA_USER            Impala login username
  IMPALA_PASSWORD        Impala password (LDAP auth)
  IMPALA_AUTH_MODE       ldap | kerberos | plain (default: ldap)
  QDRANT_URL             Qdrant HTTP base URL
  QDRANT_COLLECTION      Qdrant collection name (default: regulation_chunks)
  FILE_STORAGE_PATH      Root path where uploaded PDFs are stored
  EMBEDDING_ENDPOINT_URL GPU embedding endpoint URL (empty = local CPU fallback)
  EMBEDDING_ENDPOINT_API_KEY
  POLL_INTERVAL_SECONDS  Seconds between polls (default: 60)
  CDSW_APP_PORT / PORT   Port assigned by CAI (auto-detected)

Upload API:
  POST /upload
    Content-Type: multipart/form-data
    Fields:
      file      (required) — the PDF file
      category  (optional) — document category for Qdrant filtering
                             e.g. "operasional", "regulasi", "kebijakan"
                             default: "umum"
      version   (optional) — document version tag, e.g. "v1", "v2" (default: "v1")

  Response 200:
    {"status": "registered", "document_id": "<uuid>", "document_name": "<filename>",
     "category": "<category>", "version": "<version>", "message": "..."}

  Response 400: validation error (not a PDF, empty file, etc.)
  Response 500: Impala registration error

CAI Application form:
  Name:          bpjstk-pdf-indexing
  Script:        bpjstk/cai/pdf_indexing/pdf_indexing_entry.py
  Engine Kernel: Python 3.10 or 3.11
  vCPU / RAM:    2 vCPU / 4 GiB
  GPU:           None
  Unauthenticated Access: ☑ (required for upload endpoint from internal network)

Example upload:
  curl -X POST http://<APP_URL>/upload \\
    -F "file=@Peraturan_Operasional.pdf" \\
    -F "category=operasional"
"""

import io
import json
import logging
import mimetypes
import os
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


_REQUIRED_PACKAGES = [
    "impyla", "httpx", "pydantic", "pydantic_settings",
    "pdfplumber", "qdrant_client", "sentence_transformers",
]

_DEFAULT_POLL_INTERVAL = 60  # seconds
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def resolve_port() -> int:
    raw = os.getenv("CDSW_APP_PORT") or os.getenv("PORT") or "8099"
    try:
        return int(raw)
    except ValueError:
        return 8099


def resolve_project_root() -> Path:
    try:
        here = Path(__file__).resolve().parent
        if (here / "src").exists():
            return here
    except NameError:
        pass

    cwd = Path.cwd()
    candidates = [cwd / "bpjstk", cwd]
    try:
        for entry in sorted(cwd.iterdir()):
            if entry.is_dir():
                candidates.append(entry)
    except Exception:
        pass

    for c in candidates:
        if (c / "src" / "rag" / "indexing" / "service.py").exists():
            return c

    logging.warning("Could not locate project root. cwd=%s", cwd)
    return cwd


def _missing_packages() -> list:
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

    logging.warning("Missing packages: %s — installing ...", missing)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file), "-q"],
        cwd=str(project_root),
        env=env,
        check=True,
    )
    logging.info("Dependencies installed.")


# ---------------------------------------------------------------------------
# Multipart form parser (stdlib only — no external deps)
# ---------------------------------------------------------------------------

def _parse_multipart(body: bytes, content_type: str) -> dict[str, bytes | str]:
    """
    Parse a multipart/form-data body.
    Returns dict with keys from form fields.
    File field value is raw bytes; text fields are str.
    """
    import email
    import email.policy

    # Build a complete MIME message so email.message_from_bytes can parse it
    mime_source = b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
    msg = email.message_from_bytes(mime_source, policy=email.policy.compat32)

    result: dict[str, bytes | str] = {}
    for part in msg.walk():
        disposition = part.get("Content-Disposition", "")
        if not disposition:
            continue
        params = dict(
            p.strip().split("=", 1)
            for p in disposition.split(";")[1:]
            if "=" in p
        )
        name = params.get("name", "").strip('"')
        filename = params.get("filename", "").strip('"')
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        if filename:
            result[name] = payload
            result[f"_filename_{name}"] = filename
        else:
            result[name] = payload.decode("utf-8", errors="replace").strip()

    return result


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    """
    Handles:
      GET  /health  — health probe
      POST /upload  — PDF upload + Impala registration
    """

    _project_root: Path = Path(".")

    def do_GET(self):
        if self.path in ("/health", "/"):
            self._send_json(200, {"status": "ok", "service": "pdf-indexing"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/upload":
            self._handle_upload()
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_upload(self):
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json(400, {"error": "Content-Type must be multipart/form-data"})
            return

        length = int(self.headers.get("Content-Length", 0))
        if length > _MAX_UPLOAD_BYTES:
            self._send_json(400, {
                "error": f"File too large. Max size: {_MAX_UPLOAD_BYTES // 1024 // 1024} MB"
            })
            return
        if length == 0:
            self._send_json(400, {"error": "Empty request body"})
            return

        body = self.rfile.read(length)

        try:
            parts = _parse_multipart(body, content_type)
        except Exception as exc:
            logging.error("multipart parse error: %s", exc)
            self._send_json(400, {"error": f"Cannot parse multipart body: {exc}"})
            return

        file_bytes = parts.get("file")
        filename = parts.get("_filename_file", "")
        category = str(parts.get("category", "umum")).strip() or "umum"
        version = str(parts.get("version", "v1")).strip() or "v1"

        if not file_bytes or not filename:
            self._send_json(400, {"error": "Missing 'file' field in multipart form"})
            return

        if not str(filename).lower().endswith(".pdf"):
            self._send_json(400, {"error": f"Only PDF files are accepted. Got: {filename}"})
            return

        if len(file_bytes) == 0:
            self._send_json(400, {"error": "Uploaded file is empty"})
            return

        # Save file to FILE_STORAGE_PATH
        storage_root = Path(os.getenv("FILE_STORAGE_PATH", "/tmp/pdf_storage"))
        storage_root.mkdir(parents=True, exist_ok=True)

        document_id = str(uuid.uuid4())
        # Sanitize filename: keep only safe chars
        safe_name = "".join(
            c if c.isalnum() or c in "._- " else "_"
            for c in str(filename)
        ).strip()
        dest_path = storage_root / f"{document_id}_{safe_name}"

        try:
            dest_path.write_bytes(file_bytes)
            logging.info("PDF saved: %s (%d bytes)", dest_path, len(file_bytes))
        except OSError as exc:
            logging.error("Failed to save PDF: %s", exc)
            self._send_json(500, {"error": f"Failed to save file: {exc}"})
            return

        # Register in Impala
        try:
            self._register_document(
                document_id=document_id,
                document_name=str(filename),
                source_path=str(dest_path),
                category=category,
                version=version,
            )
        except Exception as exc:
            logging.error("Impala registration failed: %s", exc)
            # Clean up saved file since registration failed
            try:
                dest_path.unlink()
            except OSError:
                pass
            self._send_json(500, {
                "error": f"File saved but Impala registration failed: {exc}. "
                         "Check IMPALA_HOST / IMPALA_USER / IMPALA_PASSWORD env vars."
            })
            return

        logging.info(
            "Document registered: id=%s name=%s category=%s version=%s",
            document_id, filename, category, version,
        )
        self._send_json(200, {
            "status": "registered",
            "document_id": document_id,
            "document_name": str(filename),
            "category": category,
            "version": version,
            "message": (
                f"PDF '{filename}' registered successfully. "
                "The indexing pipeline will process it within the next poll interval."
            ),
        })

    def _register_document(
        self,
        document_id: str,
        document_name: str,
        source_path: str,
        category: str,
        version: str,
    ) -> None:
        from src.impala.client import execute_write  # type: ignore

        now = __import__("datetime").datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        sql = """
            INSERT INTO rag_meta.pdf_document_registry
                (document_id, document_name, document_version, source_path,
                 category, uploaded_at, status, error_message)
            VALUES (?, ?, ?, ?, ?, ?, 'NEW', NULL)
        """
        execute_write(sql, (document_id, document_name, version, source_path, category, now))

    def _send_json(self, code: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        logging.info("HTTP %s", fmt % args)


# ---------------------------------------------------------------------------
# Indexing loop
# ---------------------------------------------------------------------------

def _run_indexing_loop(poll_interval: int) -> None:
    logging.info("Indexing loop starting (poll_interval=%ds)", poll_interval)

    from src.rag.indexing.service import run_pending  # type: ignore

    while True:
        try:
            results = run_pending()
            if results:
                indexed = sum(1 for r in results if r.status == "INDEXED")
                errored = sum(1 for r in results if r.status == "ERROR")
                logging.info(
                    "Indexing poll complete: indexed=%d errored=%d total=%d",
                    indexed, errored, len(results),
                )
                for r in results:
                    if r.status == "ERROR":
                        logging.warning(
                            "Document index error: document_id=%s name=%s error=%s",
                            r.document_id, r.document_name, r.error_message,
                        )
            else:
                logging.debug("No NEW documents found.")
        except Exception as exc:
            logging.error("Indexing poll failed (will retry): %s", exc, exc_info=True)

        time.sleep(poll_interval)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Starting BPJSTK PDF Indexing Application")
    logging.info("Working directory: %s", Path.cwd())

    port = resolve_port()
    poll_interval = int(os.getenv("POLL_INTERVAL_SECONDS", str(_DEFAULT_POLL_INTERVAL)))

    project_root = resolve_project_root()
    logging.info("Resolved project root: %s", project_root)
    logging.info("Poll interval: %ds", poll_interval)

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{project_root}:{existing_pythonpath}" if existing_pythonpath else str(project_root)
    )
    sys.path.insert(0, str(project_root))

    ensure_dependencies(project_root, env)

    # Give Handler access to project_root for src.* imports
    _Handler._project_root = project_root

    # Start indexing loop in background thread
    indexing_thread = threading.Thread(
        target=_run_indexing_loop, args=(poll_interval,), daemon=True
    )
    indexing_thread.start()

    # HTTP server runs in main thread (blocks forever)
    server = HTTPServer(("0.0.0.0", port), _Handler)
    logging.info(
        "PDF Indexing HTTP server listening on port %d — POST /upload ready", port
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
