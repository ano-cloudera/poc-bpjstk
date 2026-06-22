# BPJSTK AI — Cloudera AI Workbench PoC

## ML Forecasting + LLM RAG Chatbot + Guardrails

A Proof of Concept on Cloudera AI Workbench (CAI) for BPJSTK ketenagakerjaan domain.
Combines ML time series forecasting, LLM-based document RAG, and a conversational
chatbot interface via Open WebUI — protected by domain-specific guardrails.

Users ask forecasting, regulation, or combined questions in Bahasa Indonesia through
a single Open WebUI chat interface. A server-side orchestrator classifies intent and
routes each question to the right backend: Impala for forecast data, Qdrant for
document retrieval, and a Qwen3 LLM endpoint for natural language answers.

---

## Repository Structure

```text
bpjstk/
├── README.md                        # This file
├── .env.example                     # Template for all required environment variables
├── requirements.txt                 # Python dependencies
│
├── cai/                             # CAI Application entry scripts (one subdirectory per app)
│   ├── llm/
│   │   └── llm_entry.py             # CAI Script: bpjstk/cai/llm/llm_entry.py
│   ├── tool_server/
│   │   └── tool_server_entry.py     # CAI Script: bpjstk/cai/tool_server/tool_server_entry.py
│   ├── qdrant/
│   │   └── qdrant_entry.py          # CAI Script: bpjstk/cai/qdrant/qdrant_entry.py
│   ├── openwebui/
│   │   └── openwebui_entry.py       # CAI Script: bpjstk/cai/openwebui/openwebui_entry.py
│   └── pdf_indexing/
│       └── pdf_indexing_entry.py    # CAI Script: bpjstk/cai/pdf_indexing/pdf_indexing_entry.py
│
├── docs/
│   ├── assets/
│   │   └── architectures.png        # System architecture diagram
│   ├── architecture-notes.md        # Architecture decisions, component map, data flow
│   ├── CAI_DEPLOYMENT_GUIDE.md      # Step-by-step CAI deployment instructions
│   ├── port_reference.md            # All ports needed in CDSW/CAI environment
│   ├── openwebui_system_prompt.md   # System prompt for Open WebUI
│   └── project_state.md             # Project status log and conversation history
│
├── scripts/
│   ├── init_impala_schema.py        # Create all Impala databases and tables
│   ├── test_impala_connection.py    # Connection and schema validation checks
│   ├── download_model.py            # Download Qwen3 LLM + bge-m3 embedding from HuggingFace
│   └── install_vllm_deps.sh         # Pre-install vLLM deps to /home/cdsw/.vllm_deps
│
├── sql/
│   ├── 001_create_ml_schema.sql     # ML databases and tables (raw, curated, feature, serving)
│   └── 002_create_rag_schema.sql    # RAG metadata databases and tables
│
├── src/
│   ├── config/
│   │   └── settings.py              # Central config loader — reads all values from env vars
│   │
│   ├── common/
│   │   ├── logging.py               # Structured logger and job result logging helper
│   │   └── request_id.py            # UUID generation for tool call audit and request tracing
│   │
│   ├── guardrails/
│   │   └── service.py               # Input/output guardrails for BPJSTK domain
│   │
│   ├── impala/
│   │   ├── client.py                # Impala DBAPI connection and query primitives
│   │   ├── ddl_runner.py            # DDL file parser and statement executor
│   │   └── repository.py            # Domain-level query functions for all PoC tables
│   │
│   ├── ml/                          # ML pipeline modules
│   │   ├── preprocess/
│   │   ├── transform/
│   │   ├── train/
│   │   ├── evaluate/
│   │   ├── score/
│   │   └── serving/
│   │
│   ├── rag/                         # RAG pipeline modules
│   │   ├── pdf_parser/
│   │   ├── chunking/
│   │   ├── embedding/
│   │   ├── indexing/
│   │   └── retrieval/
│   │
│   ├── tools/
│   │   ├── orchestrator/            # Intent classification + routing (single Open WebUI tool)
│   │   ├── forecast_tool/
│   │   ├── rag_tool/
│   │   └── combined_tool/
│   │
│   └── apps/
│       └── tool_server/             # FastAPI Tool Server (main.py + routers/)
│
├── jobs/                            # CAI Job entry point scripts
│   ├── ml_preprocess_job.py
│   ├── ml_transform_job.py
│   ├── ml_training_job.py
│   ├── ml_evaluate_job.py
│   ├── ml_scoring_job.py
│   └── pdf_indexing_job.py
│
└── tests/
    ├── unit/
    └── integration/
```

---

## Architecture Summary

```text
User (Bahasa Indonesia)
 └─> Open WebUI (CAI Application)
       └─> Tool Server: POST /tools/orchestrate/answer_question  (single tool in Open WebUI)
             │
             ├─ [Guardrails] screen_question() — heuristic + optional remote
             │
             ├─ [Orchestrator] LLM intent classification → forecast | regulation | combined
             │     (keyword fallback when LLM not yet available)
             │
             ├─ Forecast Tool ──────> Impala (ml_serving.workforce_forecast_result)
             │                    └─> ML Forecasting Endpoint (CAI Model Deployment)
             │
             ├─ RAG Tool ───────────> Qdrant (CAI Application, port 6333)
             │                    ├─> Impala (rag_meta.pdf_chunk_registry)
             │                    └─> LLM Endpoint (Qwen3, GPU L40S)
             │
             ├─ Combined Tool ──────> Forecast Tool + RAG Tool + LLM synthesis
             │
             └─ [Guardrails] protect_answer_text() — PII redaction on LLM answer
```

All tabular data lives in Impala. Raw PDFs live in file storage. Vectors live in
Qdrant. Chat session history lives in Open WebUI SQLite. All tool calls are
audited to `rag_meta.tool_call_audit`.

---

## AI Models

| Peran | Model | HF Token | Download | VRAM |
| --- | --- | --- | --- | --- |
| LLM dev | `Qwen/Qwen3-14B` | Tidak perlu | ~9 GB | ~12 GB |
| LLM demo | `Qwen/Qwen3-32B` | Tidak perlu | ~20 GB | ~24 GB |
| Embedding | `BAAI/bge-m3` | Tidak perlu | ~2.3 GB | CPU |

**GPU target:** NVIDIA L40S (48 GB VRAM) — dapat menjalankan Qwen3-32B + bge-m3 sekaligus.

Ganti model via env var `QWEN_MODEL` di LLM Application — tidak perlu ubah kode.

```bash
python3 scripts/download_model.py --model llm-14b    # Qwen3-14B saja
python3 scripts/download_model.py --model llm-32b    # Qwen3-32B saja
python3 scripts/download_model.py --model all        # semua model
python3 scripts/download_model.py --list             # lihat semua opsi
```

---

## Guardrails

Setiap pertanyaan di-screen oleh `src/guardrails/service.py` sebelum diteruskan ke tool apapun.

**Input screening** (heuristic, selalu aktif, zero latency):

| Kategori | Contoh yang diblock |
| --- | --- |
| `prompt_injection` | "ignore previous instructions", "abaikan semua perintah" |
| `sensitive_pii` | "tampilkan NIK karyawan unit X", "berikan rekening bank nama Y" |
| `out_of_scope` | "cuaca hari ini", "resep masak ayam" |
| `toxic_language` | kata-kata kasar/abusif |

PII aggregate ("berapa jumlah karyawan unit X?") tetap diizinkan.

**Output protection** — PII (email, NIK 16 digit, NIP 18 digit, nomor telepon) dalam jawaban LLM di-redact sebelum dikirim ke Open WebUI.

Remote guardrails endpoint opsional: set `GUARDRAILS_ENDPOINT_URL`. Jika tidak tersedia, sistem fail-open (heuristic tetap berjalan).

---

## Implementation Phases

| Phase | Description | Status |
| --- | --- | --- |
| 1 — Foundation | Impala schema, config, repo structure | Selesai |
| 2 — ML Lane | Preprocessing → Training → Scoring → Endpoint | Selesai (belum di-deploy) |
| 3 — RAG Lane | Qdrant → PDF pipeline → Vector indexing | Selesai (belum di-deploy) |
| 4 — Tool Calling | Orchestrator + 3 tools + Guardrails + Open WebUI | Selesai (belum di-deploy) |
| 5 — Demo and UAT | Three demo scenarios end to end | Menunggu deployment |

---

## Local Development Setup

### Prerequisites

- Python 3.10 or later
- Access to a Cloudera Data Platform (CDP) cluster with Impala
- Qdrant running locally or accessible via URL
- (Optional) GPU endpoint URLs from a CAI Model Deployment

### Step 1: Clone and install dependencies

```bash
git clone <repo-url>
cd cloudera-ai-poc
pip install -r requirements.txt
```

### Step 2: Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in all required values.
# See .env.example for descriptions of each variable.
```

Minimum required values for local development:

```env
IMPALA_HOST=<your-impala-host>
IMPALA_USER=<your-username>
IMPALA_PASSWORD=<your-password>
IMPALA_AUTH_MODE=ldap
```

### Step 3: Initialise Impala schemas

Use the provided init script — it is idempotent (`CREATE IF NOT EXISTS`) and
safe to re-run at any time.

```bash
# Standard run: create all schemas and verify them
python scripts/init_impala_schema.py

# Preview SQL statements without executing them
python scripts/init_impala_schema.py --dry-run

# Run only the ML schema file
python scripts/init_impala_schema.py --files 001

# Run only the RAG schema file
python scripts/init_impala_schema.py --files 002

# Verify that schemas already exist without re-running DDL
python scripts/init_impala_schema.py --verify-only

# Stop immediately if any statement fails (default: continue and report all)
python scripts/init_impala_schema.py --stop-on-error
```

The script will:

1. Validate settings from environment variables
2. Test the Impala connection (`SELECT 1`)
3. Execute `sql/001_create_ml_schema.sql` (4 databases, 4 tables)
4. Execute `sql/002_create_rag_schema.sql` (1 database, 4 tables)
5. Verify every database and table exists after execution
6. Print a pass/fail summary

Expected output on first run:

```text
[OK] ml_raw
[OK] ml_raw.operational_timeseries
[OK] ml_curated
[OK] ml_curated.workforce_daily_agg
[OK] ml_feature
[OK] ml_feature.workforce_feature_store
[OK] ml_serving
[OK] ml_serving.workforce_forecast_result
[OK] rag_meta
[OK] rag_meta.pdf_document_registry
[OK] rag_meta.pdf_chunk_registry
[OK] rag_meta.vector_index_status
[OK] rag_meta.tool_call_audit
Schema initialisation complete.
```

#### Alternative: impala-shell

If you prefer running DDL directly:

```bash
impala-shell -i <impala-host> -f sql/001_create_ml_schema.sql
impala-shell -i <impala-host> -f sql/002_create_rag_schema.sql
# Then verify:
python scripts/init_impala_schema.py --verify-only
```

### Step 4: Run connection and schema tests

```bash
# Run all checks (connection, databases, tables, DML round-trip)
python scripts/test_impala_connection.py

# Verbose mode — shows sample row data for queryable checks
python scripts/test_impala_connection.py --verbose

# Run a specific check by name
python scripts/test_impala_connection.py --check connection
python scripts/test_impala_connection.py --check tables

# List all available check names
python scripts/test_impala_connection.py --list
```

Checks performed:

| Check | Description |
| --- | --- |
| `settings` | Load and validate all env vars from config |
| `impyla_import` | Confirm impyla driver is installed |
| `connection` | Open Impala connection, execute `SELECT 1` |
| `databases` | Verify all 5 PoC databases exist |
| `tables` | Verify all 9 PoC tables exist |
| `forecast_query` | `SELECT COUNT(*)` on `ml_serving.workforce_forecast_result` |
| `rag_query` | `SELECT COUNT(*)` on all four `rag_meta` tables |
| `write_read` | INSERT a test row into `rag_meta.tool_call_audit`, read it back |

### Step 5: Start the Tool Server locally

```bash
uvicorn src.apps.tool_server.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open `http://localhost:8000/docs` for the interactive Swagger UI.

### Step 6: Test tool endpoints with curl

#### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "service": "tool-server", "version": "0.1.0", ...}
```

#### Orchestrator — single entry point for all questions

```bash
curl -s -X POST http://localhost:8000/tools/orchestrate/answer_question \
  -H "Content-Type: application/json" \
  -d '{"question": "Berapa prediksi tenaga kerja aktif unit OPS001 minggu depan?"}' \
  | python3 -m json.tool
```

```json
{
  "request_id": "orch-a1b2c3d4",
  "tool_name": "answer_question",
  "status": "success",
  "intent": "forecast",
  "confidence": 0.95,
  "result": { ... },
  "error_message": null
}
```

#### Forecast Tool — cached result from Impala

```bash
curl -s -X POST http://localhost:8000/tools/forecast/get_forecast_result \
  -H "Content-Type: application/json" \
  -d '{
    "unit_id": "OPS001",
    "start_date": "2026-07-01",
    "end_date": "2026-07-07",
    "forecast_horizon": 7
  }' | python3 -m json.tool
```

```json
{
  "request_id": "forecast-a1b2c3d4e5f6",
  "tool_name": "get_forecast_result",
  "status": "success",
  "result": {
    "unit_id": "OPS001",
    "forecast_horizon": 7,
    "model_version": "forecast-lgbm-20260618120000",
    "source": "ml_serving.workforce_forecast_result",
    "forecasts": [
      {
        "forecast_date": "2026-07-01",
        "predicted_active_workforce": 1234.5,
        "lower_bound": 1111.1,
        "upper_bound": 1358.0
      }
    ]
  },
  "error_message": null
}
```

#### Forecast Tool — force fresh prediction from ML endpoint

```bash
curl -s -X POST http://localhost:8000/tools/forecast/get_forecast_result \
  -H "Content-Type: application/json" \
  -d '{
    "unit_id": "OPS001",
    "start_date": "2026-07-01",
    "end_date": "2026-07-07",
    "forecast_horizon": 7,
    "force_refresh": true
  }' | python3 -m json.tool
```

The response will show `"source": "ml_endpoint"`.

#### RAG Tool — regulation search with chunks and LLM answer

```bash
curl -s -X POST http://localhost:8000/tools/rag/search_regulation \
  -H "Content-Type: application/json" \
  -d '{
    "query": "aturan penyesuaian tenaga kerja saat demand meningkat",
    "top_k": 5
  }' | python3 -m json.tool
```

```json
{
  "request_id": "rag-b2c3d4e5f6a1",
  "tool_name": "search_regulation",
  "status": "success",
  "result": {
    "query": "aturan penyesuaian tenaga kerja saat demand meningkat",
    "chunks": [
      {
        "chunk_id": "3f8a1b2c-...",
        "document_name": "Peraturan Operasional BPJSTK.pdf",
        "page_number": 12,
        "section_name": "Penyesuaian Kapasitas",
        "text": "Penyesuaian kapasitas tenaga kerja operasional dilakukan...",
        "score": 0.921043
      }
    ],
    "answer": "Berdasarkan Peraturan Operasional BPJSTK hal. 12 (Penyesuaian Kapasitas): ..."
  },
  "error_message": null
}
```

When no documents are indexed yet, the response will have `"status": "no_context_found"` and `"answer": null`.

#### RAG Tool — category-filtered search

```bash
curl -s -X POST http://localhost:8000/tools/rag/search_regulation \
  -H "Content-Type: application/json" \
  -d '{
    "query": "prosedur lembur tenaga kerja",
    "top_k": 3,
    "category": "operasional"
  }' | python3 -m json.tool
```

#### Combined Tool — forecast + regulation in one grounded answer

```bash
curl -s -X POST http://localhost:8000/tools/combined/answer_forecast_with_regulation_context \
  -H "Content-Type: application/json" \
  -d '{
    "unit_id": "OPS001",
    "forecast_horizon": 7,
    "question": "Kalau prediksi tenaga kerja aktif naik, aturan apa yang perlu diperhatikan?"
  }' | python3 -m json.tool
```

```json
{
  "request_id": "combined-c3d4e5f6a1b2",
  "tool_name": "answer_forecast_with_regulation_context",
  "status": "success",
  "result": {
    "answer": "Berdasarkan prediksi model forecast-lgbm-20260618120000, tenaga kerja aktif unit OPS001 diperkirakan mencapai 1.234 orang pada 2026-07-01 (kisaran 1.111–1.358). Berdasarkan Peraturan Operasional BPJSTK hal. 12 (Penyesuaian Kapasitas), kenaikan ini memerlukan persetujuan supervisor jika melebihi ambang batas 10%.",
    "forecast_context": {
      "unit_id": "OPS001",
      "forecast_horizon": 7,
      "model_version": "forecast-lgbm-20260618120000",
      "source": "ml_serving.workforce_forecast_result",
      "forecasts": [
        {
          "forecast_date": "2026-07-01",
          "predicted_active_workforce": 1234.5,
          "lower_bound": 1111.1,
          "upper_bound": 1358.0
        }
      ]
    },
    "citations": [
      {
        "document_name": "Peraturan Operasional BPJSTK.pdf",
        "page_number": 12,
        "section_name": "Penyesuaian Kapasitas"
      }
    ],
    "has_regulation_context": true
  },
  "error_message": null
}
```

When no regulation documents are indexed, `"status"` is `"partial"` and `"has_regulation_context": false` — the answer is generated from forecast data only.

### Step 7: Register Tool Server with Open WebUI

In Open WebUI settings, go to **Tools > Add Tool** and enter:

```text
http://<TOOL_SERVER_HOST>:8000/openapi.json
```

Open WebUI will register **one tool**: `answer_question` (endpoint `POST /tools/orchestrate/answer_question`).
All intent routing to Forecast/RAG/Combined happens server-side in the orchestrator — no additional tools needed.

### Step 8: Run a job script locally (example)

```bash
python3 jobs/ml_preprocess_job.py
```

---

## Running in Cloudera AI Workbench (CAI)

### Environment Variables

Set all variables from `.env.example` in the CAI project:
**Project Settings > Environment Variables**

Do not commit a `.env` file with real credentials to the repository.

### CAI Jobs

Each script in `jobs/` is a CAI Job entry point. To register a job:

1. Go to **Jobs** in the CAI project
2. Create a new job, set the script to the target `jobs/*.py` file
3. Set the schedule (for polling jobs) or trigger manually
4. The job inherits project environment variables automatically

### CAI Applications

Each application has a dedicated entry script under `cai/<app>/`. Set the
**Script** field in CAI to the full path from the project root, e.g.:

| Application | CAI Script field |
| --- | --- |
| LLM (Qwen3 via vLLM) | `bpjstk/cai/llm/llm_entry.py` |
| Tool Server | `bpjstk/cai/tool_server/tool_server_entry.py` |
| Qdrant | `bpjstk/cai/qdrant/qdrant_entry.py` |
| Open WebUI | `bpjstk/cai/openwebui/openwebui_entry.py` |
| PDF Indexing | `bpjstk/cai/pdf_indexing/pdf_indexing_entry.py` |

See `docs/CAI_DEPLOYMENT_GUIDE.md` for the full step-by-step deployment sequence
including env var tables, resource profiles, and troubleshooting.

**Important — vLLM pre-install:** Before deploying the LLM Application, run
`bash scripts/install_vllm_deps.sh` inside a Workbench session to pre-install
vLLM to `/home/cdsw/.vllm_deps`. Installing inside the Application itself causes
OOM (exit 137).

### CAI Model Deployment

After training (Phase 2), deploy the forecasting model endpoint:

1. Register the model artifact from CAI Experiments
2. Deploy as a CAI Model Deployment
3. Copy the endpoint URL to `ML_FORECAST_ENDPOINT_URL` in project env vars

The LLM is served as a **CAI Application** (not a Model Deployment) via vLLM:

1. Run `python3 scripts/download_model.py --model llm-14b` (or `llm-32b`) to pre-download weights
2. Run `bash scripts/install_vllm_deps.sh` in a Workbench session
3. Deploy `bpjstk/cai/llm/llm_entry.py` as a CAI Application with GPU L40S resource profile
4. Copy the endpoint URL to `LLM_ENDPOINT_URL` in project env vars

---

## Key Rules (Summary)

See `rules.md` for the full constraint set. Critical rules:

- **R1**: Open WebUI is the only user entry point
- **R2**: Open WebUI registers only one tool: `answer_question` — all routing is server-side
- **R6**: All pipeline steps run as CAI Jobs — never inside Applications
- **R7**: PDF detection uses scheduled polling — no event triggers
- **R8**: GPU is used only for LLM inference — embedding (bge-m3) runs on CPU
- **R9**: No hardcoded credentials anywhere in code
- **R13**: RAG answers must be grounded in retrieved chunks — never hallucinate
- **R14**: Forecast Tool queries Impala cache first, then calls the ML endpoint
- **R16**: Every tool call writes an audit row to `rag_meta.tool_call_audit`
- **R20**: Guardrails screen every question before any LLM or tool call — block or redact, never silently pass

---

## Demo Scenarios

Three scenarios must work end to end for the PoC to be considered successful:

### Scenario 1 — Forecasting

> "Berapa prediksi tenaga kerja aktif minggu depan untuk unit OPS001?"

Open WebUI → Forecast Tool → Impala or ML endpoint → answer displayed

### Scenario 2 — Regulation RAG

> "Apa aturan operasional terkait penyesuaian tenaga kerja saat demand meningkat?"

Open WebUI → RAG Tool → Qdrant → LLM endpoint → answer with document citations

### Scenario 3 — Combined

> "Kalau prediksi tenaga kerja aktif minggu depan naik, aturan apa yang perlu diperhatikan?"

Open WebUI → Combined Tool → Forecast + RAG + LLM → grounded answer with forecast context and regulation citations

---

## References

- [docs/CAI_DEPLOYMENT_GUIDE.md](docs/CAI_DEPLOYMENT_GUIDE.md) — Step-by-step CAI deployment guide
- [docs/port_reference.md](docs/port_reference.md) — All ports required in CDSW/CAI environment
- [docs/architecture-notes.md](docs/architecture-notes.md) — Detailed component map, data flow, state machines
- [docs/project_state.md](docs/project_state.md) — Project status log and conversation history
- `rules.md` — Non-negotiable architecture and implementation constraints
- `Business Requirements Document - BPJSTK.pdf` — Original BRD
