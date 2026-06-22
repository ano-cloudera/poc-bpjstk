# BPJSTK — Cloudera AI Deployment Guide

## Overview

This guide walks through deploying the BPJSTK PoC on Cloudera AI Workbench (CAI).
The system consists of 4 CAI Applications, 6 CAI Jobs, 2 CAI Model Deployments,
and 1 schema initialization step — all wired together via environment variables.

**Deploy in the order listed.** Later components depend on URLs and services
from earlier ones.

---

## Prerequisites

- CAI Project created and cloned: `bpjstk` repo checked out to project root
- Impala access: host, port, credentials, auth mode
- GPU quota available for LLM and Embedding endpoints (NVIDIA L40S or equivalent)
- `/home/cdsw/` persistent storage (default in all CAI sessions)

---

## Step 0 — Initialize Impala Schema

Run once before deploying any Application or Job.

Open a CAI Session (Python 3.10+, CPU, 2 vCPU / 4 GiB) and run:

```bash
# Install dependencies
pip install -r requirements.txt -q

# Initialize all Impala schemas and tables
python scripts/init_impala_schema.py
```

This creates the following Impala databases and tables:

| Database | Tables |
|---|---|
| `ml_raw` | `operational_timeseries` |
| `ml_curated` | `workforce_daily_agg` |
| `ml_feature` | `workforce_feature_store` |
| `ml_serving` | `workforce_forecast_result` |
| `rag_meta` | `pdf_document_registry`, `pdf_chunk_registry`, `vector_index_status`, `tool_call_audit` |

Verify connectivity first:
```bash
python scripts/test_impala_connection.py
```

---

## Step 1 — Deploy Qdrant Application

Qdrant is the vector store for RAG. It must be running before the Tool Server
or PDF Indexing Application starts.

### CAI Application Form

| Field | Value |
|---|---|
| Name | `bpjstk-qdrant` |
| Script | `bpjstk/cai/qdrant/qdrant_entry.py` |
| Engine Kernel | Python 3.10 or 3.11 |
| vCPU | 2 |
| RAM | 4 GiB |
| GPU | None |
| Unauthenticated Access | ☑ Enabled |

### Environment Variables

| Variable | Value | Notes |
|---|---|---|
| `QDRANT_STORAGE_PATH` | `/home/cdsw/qdrant_storage` | Persists across restarts |

> `CDSW_APP_PORT` is injected automatically by CAI — do not set it manually.

### First Start Behavior

On first start, the entry script downloads the Qdrant binary (~50 MB) from
GitHub releases to `/home/cdsw/.qdrant/qdrant`. Subsequent starts skip the
download.

### Verification

Once status is **Running**, note the Application URL (e.g.
`https://bpjstk-qdrant.<cai-domain>`). Test:

```bash
curl https://bpjstk-qdrant.<cai-domain>/healthz
# Expected: {"title":"qdrant - healthy","version":"...","commit":"..."}
```

---

## Step 2 — Deploy Tool Server Application

The Tool Server is the core API — it exposes the three tools (Forecast, RAG,
Combined) as an OpenAPI-compatible endpoint that Open WebUI registers as tool
server.

### CAI Application Form

| Field | Value |
|---|---|
| Name | `bpjstk-tool-server` |
| Script | `bpjstk/cai/tool_server/tool_server_entry.py` |
| Engine Kernel | Python 3.10 or 3.11 |
| vCPU | 2 |
| RAM | 4 GiB |
| GPU | None |
| Unauthenticated Access | ☑ Enabled |

### Environment Variables

| Variable | Required | Example Value | Notes |
|---|---|---|---|
| `IMPALA_HOST` | ✅ | `impala-coord.corp.internal` | Impala coordinator hostname |
| `IMPALA_PORT` | | `21050` | Default: 21050 |
| `IMPALA_USER` | ✅ | `svc-bpjstk` | Service account username |
| `IMPALA_PASSWORD` | ✅ | `***` | LDAP password (use CAI secret store) |
| `IMPALA_AUTH_MODE` | | `ldap` | `ldap` \| `kerberos` \| `plain` |
| `IMPALA_DATABASE` | | `default` | Default Impala database |
| `QDRANT_URL` | ✅ | `https://bpjstk-qdrant.<cai-domain>` | URL from Step 1 |
| `QDRANT_COLLECTION` | | `regulation_chunks` | Default: regulation_chunks |
| `ML_FORECAST_ENDPOINT_URL` | | `https://<model-deploy-url>/predict` | From Step 5 (set after deploy) |
| `ML_FORECAST_ENDPOINT_API_KEY` | | `***` | |
| `LLM_ENDPOINT_URL` | | `https://<llm-deploy-url>/v1` | From Step 6 (set after deploy) |
| `LLM_ENDPOINT_API_KEY` | | `***` | |
| `EMBEDDING_ENDPOINT_URL` | | `https://<emb-deploy-url>/embed` | From Step 6 (set after deploy) |
| `EMBEDDING_ENDPOINT_API_KEY` | | `***` | Empty = CPU local fallback |
| `FILE_STORAGE_PATH` | | `/home/cdsw/pdf_storage` | Must match pdf_indexing app |
| `LOG_LEVEL` | | `INFO` | `DEBUG` \| `INFO` \| `WARNING` |

### Verification

```bash
curl https://bpjstk-tool-server.<cai-domain>/health
# Expected: {"status":"ok","service":"bpjstk-tool-server"}

curl https://bpjstk-tool-server.<cai-domain>/openapi.json | python3 -c "
import json,sys; d=json.load(sys.stdin)
print('Paths:', list(d['paths'].keys()))
"
# Expected paths: /tools/forecast, /tools/rag, /tools/combined, /health
```

---

## Step 3 — Deploy PDF Indexing Application

This Application continuously polls Impala for `status = 'NEW'` documents,
parses PDFs, generates embeddings, and upserts vectors into Qdrant.

### CAI Application Form

| Field | Value |
|---|---|
| Name | `bpjstk-pdf-indexing` |
| Script | `bpjstk/cai/pdf_indexing/pdf_indexing_entry.py` |
| Engine Kernel | Python 3.10 or 3.11 |
| vCPU | 2 |
| RAM | 4 GiB |
| GPU | None |
| Unauthenticated Access | ☑ Enabled (health probe only) |

### Environment Variables

| Variable | Required | Example Value | Notes |
|---|---|---|---|
| `IMPALA_HOST` | ✅ | `impala-coord.corp.internal` | |
| `IMPALA_PORT` | | `21050` | |
| `IMPALA_USER` | ✅ | `svc-bpjstk` | |
| `IMPALA_PASSWORD` | ✅ | `***` | |
| `IMPALA_AUTH_MODE` | | `ldap` | |
| `QDRANT_URL` | ✅ | `https://bpjstk-qdrant.<cai-domain>` | From Step 1 |
| `QDRANT_COLLECTION` | | `regulation_chunks` | |
| `FILE_STORAGE_PATH` | ✅ | `/home/cdsw/pdf_storage` | Must match Tool Server |
| `EMBEDDING_ENDPOINT_URL` | | `https://<emb-deploy-url>/embed` | From Step 6 (set after deploy) |
| `EMBEDDING_ENDPOINT_API_KEY` | | `***` | |
| `POLL_INTERVAL_SECONDS` | | `60` | Polling interval in seconds |

### Health Probe

A minimal HTTP server runs on `CDSW_APP_PORT` so CAI reports status as **Running**.
The actual indexing loop runs in the background thread.

```bash
curl https://bpjstk-pdf-indexing.<cai-domain>/
# Expected: {"status":"ok","service":"pdf-indexing"}
```

### Submitting a PDF for Indexing

Register a document in Impala. The poller picks it up on the next poll cycle:

```sql
INSERT INTO rag_meta.pdf_document_registry
  (document_id, document_name, source_path, category, status, created_at)
VALUES
  ('doc-001', 'PP No. 44 Tahun 2015', '/home/cdsw/pdf_storage/pp44-2015.pdf',
   'peraturan', 'NEW', now());
```

---

## Step 4 — Deploy Open WebUI Application

Open WebUI is the end-user chat interface. Register the Tool Server after it
starts so users can invoke the three tools.

### CAI Application Form

| Field | Value |
|---|---|
| Name | `bpjstk-openwebui` |
| Script | `bpjstk/cai/openwebui/openwebui_entry.py` |
| Engine Kernel | Python 3.11 |
| vCPU | 2 |
| RAM | 4 GiB |
| GPU | None |
| Unauthenticated Access | ☑ Enabled |

### Environment Variables

| Variable | Required | Example Value | Notes |
|---|---|---|---|
| `TOOL_SERVER_BASE_URL` | ✅ | `https://bpjstk-tool-server.<cai-domain>` | From Step 2 |
| `WEBUI_SECRET_KEY` | | `<random-string>` | Generate: `openssl rand -hex 32` |
| `WEBUI_AUTH` | | `False` | `False` disables login (internal PoC only) |
| `DEFAULT_MODELS` | | `bpjstk-llm` | Default model shown in UI |
| `OPENAI_API_BASE_URL` | | `https://<llm-deploy-url>/v1` | If using external OpenAI-compatible LLM |
| `OPENAI_API_KEY` | | `***` | |

### First Start Behavior

On first start, Open WebUI (~300 MB) is installed via pip. Chat history and
settings persist in `/home/cdsw/.open_webui`.

### Register Tool Server in Open WebUI

After Open WebUI starts:

1. Open `https://bpjstk-openwebui.<cai-domain>` in browser
2. Go to **Admin Panel → Settings → Tools**
3. Click **Add Tool Server**
4. Enter URL: `https://bpjstk-tool-server.<cai-domain>/openapi.json`
5. Click Save

The three tools will appear in the chat tool list:
- `get_forecast_result`
- `search_regulation`
- `answer_forecast_with_regulation_context`

---

## Step 5 — Deploy ML Forecasting Model Endpoint (CAI Model Deployment)

The forecasting model endpoint is registered under **CAI Model Deployments**
(not Applications). It serves walk-forward Prophet/LightGBM predictions.

> Deploy this **after** running the ML training pipeline (Steps 5a–5e below).

### 5a — Run ML Pipeline Jobs (in order)

Go to **CAI Jobs** and create/run each job in sequence:

| # | Job Script | Environment Variables Needed |
|---|---|---|
| 1 | `jobs/ml_preprocess_job.py` | `IMPALA_*` |
| 2 | `jobs/ml_transform_job.py` | `IMPALA_*` |
| 3 | `jobs/ml_training_job.py` | `IMPALA_*`, `FILE_STORAGE_PATH` |
| 4 | `jobs/ml_evaluation_job.py` | `IMPALA_*`, `FILE_STORAGE_PATH` |
| 5 | `jobs/ml_scoring_job.py` | `IMPALA_*`, `FILE_STORAGE_PATH` |

All ML jobs run on Python 3.10+, CPU only, 2 vCPU / 4 GiB.

After `ml_scoring_job.py` completes, check that
`FILE_STORAGE_PATH/models/champion.txt` exists and points to the best model
artifact path.

### 5b — Register Model Deployment

| Field | Value |
|---|---|
| Name | `bpjstk-forecast-model` |
| Script | `src/ml/serving/model.py` |
| Function | `api_predict` |
| Engine | Python 3.10 or 3.11 |
| vCPU | 2 |
| RAM | 4 GiB |
| GPU | None |
| Replicas | 1 |

Environment variables:

| Variable | Value |
|---|---|
| `FILE_STORAGE_PATH` | `/home/cdsw/pdf_storage` (or your artifact path) |

After deployment, copy the endpoint URL and set `ML_FORECAST_ENDPOINT_URL`
in the Tool Server Application (Step 2) environment variables. Restart the
Tool Server Application.

---

## Step 6 — Deploy LLM and Embedding Endpoints

These are GPU-backed CAI Model Deployments. Exact configuration depends on
the model(s) available in your CAI environment.

### LLM Endpoint

Any OpenAI-compatible LLM deployment (e.g. vLLM serving Llama 3 or Mistral).

After deployment:
- Copy endpoint URL → set `LLM_ENDPOINT_URL` in Tool Server and restart
- Set `OPENAI_API_BASE_URL` in Open WebUI to the same URL

### Embedding Endpoint

Sentence-transformer embedding model (e.g. `intfloat/multilingual-e5-base` for
Bahasa Indonesia + English support).

After deployment:
- Copy endpoint URL → set `EMBEDDING_ENDPOINT_URL` in both Tool Server and
  PDF Indexing Application, then restart both

> If no embedding endpoint is available, both services fall back to a local CPU
> sentence-transformers model (`all-MiniLM-L6-v2`). Vector dimension must match
> `QDRANT_VECTOR_DIM` (default: 768 for multilingual-e5-base; 384 for MiniLM).

---

## Environment Variable Quick Reference

### Shared across all Applications

| Variable | Description |
|---|---|
| `IMPALA_HOST` | Impala coordinator hostname |
| `IMPALA_PORT` | HiveServer2 port (default: 21050) |
| `IMPALA_USER` | Impala service account username |
| `IMPALA_PASSWORD` | Impala password |
| `IMPALA_AUTH_MODE` | `ldap` \| `kerberos` \| `plain` |
| `FILE_STORAGE_PATH` | Shared PDF file storage root path |

### Tool Server and PDF Indexing only

| Variable | Description |
|---|---|
| `QDRANT_URL` | Qdrant Application URL (from Step 1) |
| `QDRANT_COLLECTION` | Collection name (default: `regulation_chunks`) |
| `QDRANT_VECTOR_DIM` | Vector dimension — must match embedding model |
| `EMBEDDING_ENDPOINT_URL` | GPU embedding endpoint URL |
| `EMBEDDING_ENDPOINT_API_KEY` | API key for embedding endpoint |

### Tool Server only

| Variable | Description |
|---|---|
| `ML_FORECAST_ENDPOINT_URL` | ML Model Deployment endpoint URL (from Step 5) |
| `ML_FORECAST_ENDPOINT_API_KEY` | API key for forecast endpoint |
| `LLM_ENDPOINT_URL` | LLM endpoint base URL |
| `LLM_ENDPOINT_API_KEY` | API key for LLM endpoint |

### PDF Indexing only

| Variable | Description |
|---|---|
| `POLL_INTERVAL_SECONDS` | Seconds between Impala polls (default: 60) |

### Open WebUI only

| Variable | Description |
|---|---|
| `TOOL_SERVER_BASE_URL` | Tool Server Application URL (from Step 2) |
| `WEBUI_AUTH` | `False` to disable login (internal PoC) |
| `WEBUI_SECRET_KEY` | Session signing secret |
| `OPENAI_API_BASE_URL` | LLM base URL for chat completion |
| `OPENAI_API_KEY` | LLM API key |

---

## Deployment Order Summary

```
Step 0   Schema Init         (one-time Impala DDL)
   |
Step 1   Qdrant App          → note QDRANT_URL
   |
Step 2   Tool Server App     → needs QDRANT_URL, IMPALA_*
   |                           (ML/LLM endpoints optional at first start)
Step 3   PDF Indexing App    → needs QDRANT_URL, IMPALA_*, FILE_STORAGE_PATH
   |
Step 4   Open WebUI App      → needs TOOL_SERVER_BASE_URL
   |
Step 5   ML Jobs → ML Model Deployment  → update ML_FORECAST_ENDPOINT_URL in Tool Server
   |
Step 6   LLM + Embedding Deployments    → update LLM_ENDPOINT_URL, EMBEDDING_ENDPOINT_URL
                                          in Tool Server + PDF Indexing, then restart both
```

---

## Troubleshooting

### Application stuck at "Starting"

Check logs in **CAI Application → Logs tab**.

Common causes:
- Missing `IMPALA_HOST` or `IMPALA_USER` — check env vars in Application settings
- `requirements.txt` install failure — check pip output in logs
- Port conflict — `CDSW_APP_PORT` is auto-assigned by CAI; do not set manually

### Qdrant health check fails

```bash
# From a CAI Session:
curl <QDRANT_URL>/healthz
```

If it times out, check that the Qdrant Application has Unauthenticated Access
enabled (required for inter-app HTTP calls within the same CAI project).

### PDF stays in NEW status

1. Check PDF Indexing Application logs for errors
2. Verify `FILE_STORAGE_PATH` is the same value in both Tool Server and PDF
   Indexing Applications
3. Confirm the `source_path` in `rag_meta.pdf_document_registry` is accessible
   from the PDF Indexing Application's runtime

### Forecast Tool returns `source: fallback` instead of `source: impala`

The ML scoring job has not yet written results to
`ml_serving.workforce_forecast_result`. Run the ML pipeline jobs (Step 5a)
or set `ML_FORECAST_ENDPOINT_URL` so the live endpoint fallback works.

### Embedding dimension mismatch

If Qdrant collection was created with a different vector dim than the current
embedding model output, drop and recreate the collection:

```python
from qdrant_client import QdrantClient
client = QdrantClient(url="<QDRANT_URL>")
client.delete_collection("regulation_chunks")
# Collection is recreated automatically on next PDF indexing run
```

Then reset documents to `status = 'NEW'` and let the indexing daemon re-index.
