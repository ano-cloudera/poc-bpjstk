# Skills — Cloudera AI Workbench PoC
## ML Forecasting + LLM RAG Chatbot

This file defines the discrete implementation skills a coding agent must be able to execute to deliver this PoC.
Each skill maps directly to a deliverable in the BRD.

---

## Skill Group 1: Foundation

### SK-F1 — Setup Impala Schemas
Create DDL scripts for all Impala schemas and tables required by the PoC.

**Tables to create:**
- `ml_raw.operational_timeseries` — raw historical workforce/operational data
- `ml_curated.workforce_daily_agg` — cleaned, aggregated output of preprocessing job
- `ml_feature.workforce_feature_store` — lag, rolling, calendar, trend, seasonality features
- `ml_serving.workforce_forecast_result` — published forecast results consumed by Forecast Tool
- `rag_meta.pdf_document_registry` — PDF file metadata and status tracking (`NEW`, `PROCESSING`, `INDEXED`, `ERROR`)
- `rag_meta.pdf_chunk_registry` — chunk text, metadata, vector_id, embedding_status
- `rag_meta.vector_index_status` — Qdrant collection-level indexing audit
- `rag_meta.tool_call_audit` — per-request audit log for all tool calls

**Reference schema** (from BRD Section 13):
```sql
CREATE TABLE IF NOT EXISTS ml_serving.workforce_forecast_result (
  forecast_id STRING, unit_id STRING, forecast_date DATE,
  forecast_horizon INT, predicted_active_workforce DOUBLE,
  lower_bound DOUBLE, upper_bound DOUBLE,
  model_version STRING, generated_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rag_meta.pdf_document_registry (
  document_id STRING, document_name STRING, document_version STRING,
  source_path STRING, category STRING, uploaded_at TIMESTAMP,
  status STRING, error_message STRING
);

CREATE TABLE IF NOT EXISTS rag_meta.pdf_chunk_registry (
  chunk_id STRING, document_id STRING, document_version STRING,
  page_number INT, section_name STRING, chunk_text STRING,
  vector_id STRING, embedding_status STRING, created_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rag_meta.vector_index_status (
  index_id STRING, document_id STRING, document_version STRING,
  qdrant_collection STRING, indexed_chunk_count INT,
  status STRING, indexed_at TIMESTAMP, error_message STRING
);

CREATE TABLE IF NOT EXISTS rag_meta.tool_call_audit (
  request_id STRING, user_id STRING, tool_name STRING,
  question STRING, status STRING, response_time_ms INT, created_at TIMESTAMP
);
```

**Deliverable:** `sql/001_create_ml_schema.sql`, `sql/002_create_rag_schema.sql`

---

### SK-F2 — Impala Connection Utility
Build a reusable Impala connection module used by all jobs and tools.

- Use `impyla` or `pyodbc` with JDBC/ODBC Impala driver
- Read credentials from environment variables: `IMPALA_HOST`, `IMPALA_PORT`, `IMPALA_DATABASE`, `IMPALA_USER`, `IMPALA_AUTH_MODE`
- Expose `get_connection()`, `execute_query(sql)`, `execute_write(sql, params)` functions
- No hardcoded credentials

**Deliverable:** `src/impala/client.py`

---

### SK-F3 — Config and Environment Setup
Create a centralized config loader that reads from environment variables and `.env.example`.

Required env vars (from BRD Appendix C):
```
IMPALA_HOST, IMPALA_PORT, IMPALA_DATABASE, IMPALA_USER, IMPALA_AUTH_MODE
QDRANT_URL, QDRANT_COLLECTION
ML_FORECAST_ENDPOINT_URL, LLM_ENDPOINT_URL
FILE_STORAGE_PATH, OPENWEBUI_BASE_URL, TOOL_SERVER_BASE_URL
SQLITE_DB_PATH, LOG_LEVEL
```

**Deliverable:** `src/config/settings.py`, `.env.example`

---

### SK-F4 — Repository Structure Scaffold
Create the directory structure from BRD Appendix B:
```
cloudera-ai-poc/
  sql/
  src/common/ src/config/ src/impala/ src/ml/ src/rag/ src/tools/ src/apps/
  jobs/
  tests/unit/ tests/integration/
  requirements.txt
```

---

## Skill Group 2: ML Pipeline Lane

### SK-ML1 — Data Preprocessing Job
CAI Job script: read from `ml_raw.operational_timeseries`, clean, filter, handle missing values, write to `ml_curated.workforce_daily_agg`.

**Steps:**
1. Connect to Impala using SK-F2
2. Read raw timeseries data
3. Apply cleaning: handle nulls, remove outliers, normalize if needed
4. Filter to relevant date range and unit scope
5. Write curated output to Impala
6. Log: input row count, output row count, duration, status

**Resource:** CPU only. No GPU.

**Deliverable:** `jobs/ml_preprocess_job.py`

---

### SK-ML2 — Transformation and Feature Engineering Job
CAI Job script: read from `ml_curated.workforce_daily_agg`, generate features, write to `ml_feature.workforce_feature_store`.

**Features to generate:**
- Lag features (e.g., lag-1, lag-7, lag-14)
- Rolling statistics (rolling mean, rolling std over 7/14/30 days)
- Calendar features (day of week, week of year, month, is_holiday)
- Trend feature (linear trend component)
- Seasonality feature (Fourier terms or decomposed seasonality)

**Log:** feature set version, row count, duration.

**Resource:** CPU only.

**Deliverable:** `jobs/ml_transform_job.py`

---

### SK-ML3 — Training Job with Experiment Tracking
CAI Job script: train time series forecasting model, log to CAI Experiments.

**Steps:**
1. Read feature table from Impala
2. Train baseline model (e.g., Prophet or statsmodels SARIMAX)
3. Train improved model (e.g., LightGBM with lag features)
4. Save model artifacts to CAI project file storage
5. Log to CAI Experiments via `cml.experiments` or MLflow-compatible API:
   - Parameters: `model_name`, `model_version`, `feature_set_version`, `train_start_date`, `train_end_date`
   - Metrics: MAE, RMSE, MAPE, training duration
   - Artifact path

**Resource:** CPU unless deep learning model is used.

**Deliverable:** `jobs/ml_training_job.py`, `src/ml/train/`

---

### SK-ML4 — Evaluation Job
CAI Job script: evaluate candidate models, push metrics to CAI Experiments, select best model.

**Metrics:** MAE, RMSE, MAPE, forecast horizon accuracy.

**Steps:**
1. Load candidate model artifacts
2. Run evaluation on held-out period
3. Push all metrics to CAI Experiments run
4. Compare runs and select best candidate
5. Tag best model artifact for deployment

**Deliverable:** `jobs/ml_evaluate_job.py`, `src/ml/evaluate/`

---

### SK-ML5 — Scoring and Publishing Job
CAI Job script: load deployed model, generate predictions, write forecast results to Impala.

**Steps:**
1. Load model artifact from CAI Model Deployment endpoint or local artifact
2. Generate forecast for configured `unit_id` and `forecast_horizon`
3. Write rows to `ml_serving.workforce_forecast_result`
4. Update model version metadata in Impala
5. Log: unit count, forecast rows written, model version, duration

**Resource:** CPU for classical models.

**Deliverable:** `jobs/ml_scoring_job.py`, `src/ml/score/`

---

### SK-ML6 — ML Forecasting Model Endpoint Deployment
Deploy trained forecasting model as a CAI Model Deployment REST endpoint.

**API contract (from BRD Section 8.4.1):**

Input:
```json
{"unit_id": "OPS001", "start_date": "2026-07-01", "forecast_horizon": 30}
```

Output:
```json
{
  "unit_id": "OPS001", "forecast_horizon": 30,
  "predicted_active_workforce": 1240,
  "model_version": "forecast-v1.0.0",
  "request_id": "req-001"
}
```

**Deliverable:** `src/ml/serving/model_endpoint.py`, CAI Model Deployment config

---

## Skill Group 3: RAG Lane

### SK-RAG1 — Qdrant Application Setup
Deploy Qdrant as a dedicated CAI Application.

**Steps:**
1. Use official Qdrant Docker image or binary in CAI Application
2. Configure persistent storage volume for PoC
3. Expose HTTP port for internal access
4. Set collection name from env var `QDRANT_COLLECTION`
5. Create collection with appropriate vector dimension (match embedding model output)

**Qdrant payload fields per point:** `document_id`, `document_version`, `chunk_id`, `page_number`, `section_name`, `category`

**Deliverable:** `src/apps/qdrant/`, CAI Application config

---

### SK-RAG2 — PDF Watcher / Polling Job
CAI scheduled Job: detect new PDF documents and trigger downstream indexing pipeline.

**Steps:**
1. Query `rag_meta.pdf_document_registry` for rows with `status = 'NEW'`
2. For each new document, mark status as `PROCESSING`
3. Call or chain downstream: PDF Parsing Job → Chunking Job → Embedding Job → Vector Upsert Job
4. Log: documents found, documents triggered, duration

**Trigger:** Scheduled polling — do NOT use native CAI event triggers for PoC.

**Deliverable:** `jobs/pdf_polling_job.py`

---

### SK-RAG3 — PDF Parsing Job
CAI Job: extract text from PDF files stored in file storage.

**Steps:**
1. Read document record from `rag_meta.pdf_document_registry` where `status = 'PROCESSING'`
2. Load PDF from `source_path` (file storage)
3. Extract text per page using `pdfplumber` or `PyMuPDF`
4. Clean extracted text (remove headers/footers artifacts, extra whitespace)
5. Preserve page number and section metadata
6. Store parse result in intermediate format (e.g., JSON file or temp Impala staging)
7. Update document status; set `ERROR` with message on failure

**Resource:** CPU only.

**Deliverable:** `jobs/pdf_parse_job.py`, `src/rag/pdf_parser/`

---

### SK-RAG4 — Chunking Job
CAI Job: split parsed text into chunks and store chunk metadata in Impala.

**Steps:**
1. Read parsed document text and page metadata
2. Split into chunks using fixed-size sliding window (e.g., 512 tokens, 64 token overlap)
3. Assign each chunk a `chunk_id` (UUID)
4. Attach metadata: `document_id`, `document_version`, `page_number`, `section_name`
5. Insert chunk rows into `rag_meta.pdf_chunk_registry` with `embedding_status = 'PENDING'`
6. Prepare payload list for embedding job

**Resource:** CPU only.

**Deliverable:** `jobs/pdf_chunk_job.py`, `src/rag/chunking/`

---

### SK-RAG5 — Embedding Job
CAI Job: generate embeddings for chunks and prepare Qdrant payloads.

**Steps:**
1. Read chunks from `rag_meta.pdf_chunk_registry` where `embedding_status = 'PENDING'`
2. Call embedding model endpoint (GPU-backed CAI Model Deployment) or local embedding function
3. Produce vector per chunk
4. Update `embedding_status = 'EMBEDDED'` in Impala
5. Prepare Qdrant upsert payload: vector + metadata payload

**Resource:** GPU (NVIDIA L40S) via CAI Model Deployment embedding endpoint.

**Deliverable:** `jobs/pdf_embed_job.py`, `src/rag/embedding/`

---

### SK-RAG6 — Vector Upsert Job
CAI Job: upsert embeddings into Qdrant and update indexing status in Impala.

**Steps:**
1. Read embedded chunk payloads
2. Upsert batches to Qdrant collection via Qdrant HTTP client
3. Update `vector_id` in `rag_meta.pdf_chunk_registry`
4. Insert row into `rag_meta.vector_index_status` with `status = 'INDEXED'`
5. Update `rag_meta.pdf_document_registry` status to `INDEXED`
6. On failure, set status to `ERROR` and store `error_message`

**Deliverable:** `jobs/pdf_vector_upsert_job.py`, `src/rag/indexing/`

---

## Skill Group 4: LLM Endpoint

### SK-LLM1 — LLM Model Endpoint Deployment
Deploy LLM as a CAI Model Deployment REST endpoint backed by NVIDIA L40S GPU.

**API contract (from BRD Section 8.4.2):**

Input:
```json
{
  "system_prompt": "You are an operational regulation assistant.",
  "user_question": "Apa aturan terkait penyesuaian tenaga kerja aktif?",
  "retrieved_context": [],
  "forecast_context": {}
}
```

Output:
```json
{
  "answer": "Berdasarkan dokumen regulasi dan hasil prediksi...",
  "citations": [],
  "model_version": "llm-v1",
  "request_id": "req-llm-001"
}
```

**Resource:** GPU (NVIDIA L40S). Request GPU resource in CAI Model Deployment config.

**Deliverable:** `src/apps/tool_server/llm_client.py`, CAI Model Deployment config

---

## Skill Group 5: Tool Server and Tools

### SK-TS1 — MCP or OpenAPI Tool Server Application
Deploy the Tool Server as a CAI Application. This is the integration layer between Open WebUI and backend services.

**Implementation options:**
- **MCP pattern**: Use MCP-compatible server (e.g., `mcp` Python SDK)
- **OpenAPI pattern**: Use FastAPI with OpenAPI spec; register spec URL in Open WebUI

**Responsibilities:**
- Expose Forecast Tool, RAG Tool, Combined Tool, and Memory Tool endpoints
- Query Impala for forecast results and document metadata
- Query Qdrant for semantic search
- Call ML Forecasting Model Endpoint if needed
- Call LLM Model Endpoint if needed
- Return structured JSON tool responses
- Write to `rag_meta.tool_call_audit` after each tool call

**Deliverable:** `src/apps/tool_server/app.py`, `src/apps/tool_server/`

---

### SK-TS2 — Forecast Tool Implementation
Implement `get_forecast_result` tool within the Tool Server.

**Function name:** `get_forecast_result`

**Input:**
```json
{"unit_id": "OPS001", "start_date": "2026-07-01", "end_date": "2026-07-07", "forecast_horizon": 7}
```

**Output:**
```json
{
  "unit_id": "OPS001", "forecast_horizon": 7,
  "predicted_active_workforce": 1240,
  "model_version": "forecast-v1.0.0",
  "source": "ml_serving.workforce_forecast_result"
}
```

**Logic:**
1. Query `ml_serving.workforce_forecast_result` for matching `unit_id` and date range
2. If result exists and is fresh, return it directly (source = Impala table)
3. If result is missing or user requests new prediction, call `ML_FORECAST_ENDPOINT_URL`
4. Return structured response

**Deliverable:** `src/tools/forecast_tool/handler.py`

---

### SK-TS3 — RAG Tool Implementation
Implement `search_regulation` tool within the Tool Server.

**Function name:** `search_regulation`

**Input:**
```json
{"query": "aturan penyesuaian tim operasional saat demand meningkat", "top_k": 5}
```

**Output:**
```json
{
  "query": "...",
  "chunks": [
    {
      "chunk_id": "chunk-001",
      "document_name": "Peraturan Operasional.pdf",
      "page_number": 12,
      "section_name": "Penyesuaian Kapasitas",
      "text": "Relevant regulation text..."
    }
  ]
}
```

**Logic:**
1. Embed the query using embedding model or endpoint
2. Search Qdrant collection with `top_k` limit; apply payload filters if needed (e.g., `category`)
3. Retrieve `chunk_id` list from Qdrant results
4. Enrich with metadata from `rag_meta.pdf_chunk_registry` and `rag_meta.pdf_document_registry` in Impala
5. Return enriched chunk list with document citations

If no chunks found, return empty list and set a flag for "context not found".

**Deliverable:** `src/tools/rag_tool/handler.py`

---

### SK-TS4 — Combined Forecast and Regulation Tool Implementation
Implement `answer_forecast_with_regulation_context` tool within the Tool Server.

**Function name:** `answer_forecast_with_regulation_context`

**Input:**
```json
{"unit_id": "OPS001", "forecast_horizon": 7, "question": "Kalau prediksi tenaga kerja aktif naik, aturan apa yang perlu diperhatikan?"}
```

**Output:**
```json
{
  "answer": "Berdasarkan prediksi dan dokumen regulasi...",
  "forecast_context": {"predicted_active_workforce": 1240, "model_version": "forecast-v1.0.0"},
  "citations": [{"document_name": "Peraturan Operasional.pdf", "page_number": 12, "section_name": "Penyesuaian Kapasitas"}]
}
```

**Logic:**
1. Call Forecast Tool internally to get `forecast_context`
2. Call RAG Tool internally to get `regulatory_context` chunks
3. Compose a combined prompt:
   - System: operational assistant role
   - Inject forecast numbers into context
   - Inject regulation chunks into context
   - User question
4. Call `LLM_ENDPOINT_URL` with combined prompt
5. Return answer, forecast_context, and citations

**Deliverable:** `src/tools/combined_tool/handler.py`

---

## Skill Group 6: Applications

### SK-APP1 — Open WebUI Application Deployment
Deploy Open WebUI as a CAI Application and connect it to the Tool Server.

**Steps:**
1. Use official Open WebUI Docker image or install in CAI Application environment
2. Configure tool server connection:
   - MCP: register MCP server URL in Open WebUI settings
   - OpenAPI: register OpenAPI spec URL (`TOOL_SERVER_BASE_URL/openapi.json`) in Open WebUI tools settings
3. Set `LLM_ENDPOINT_URL` as the backend model endpoint in Open WebUI
4. Test that Open WebUI can display tool call results in the chat interface

**Deliverable:** `src/apps/openwebui/`, CAI Application config

---

### SK-APP2 — Light Memory and SQLite Session Store
Deploy lightweight chat memory as a CAI Application component.

**Purpose:** Store chat session history for conversation continuity in Open WebUI.

**Implementation:**
- SQLite database at `SQLITE_DB_PATH`
- Tables: `sessions(session_id, user_id, created_at)`, `messages(message_id, session_id, role, content, created_at)`
- Expose simple REST endpoints: `POST /session`, `POST /message`, `GET /session/{id}/messages`
- Not used for embeddings, not used for high-concurrency production workloads

**Deliverable:** `src/apps/memory/app.py`, `src/apps/memory/db.py`

---

## Skill Group 7: Testing and Validation

### SK-TEST1 — Impala Connection Test
Verify Impala connectivity and schema correctness from a CAI Session.

### SK-TEST2 — Qdrant Connectivity and Collection Test
Verify Qdrant is reachable, collection exists, and a sample vector can be upserted and searched.

### SK-TEST3 — End-to-End Tool Call Test
Manually trigger each tool from Open WebUI chat:
1. Forecasting question → Forecast Tool called → result returned
2. Regulation question → RAG Tool called → answer with citations returned
3. Combined question → Combined Tool called → grounded answer with forecast + citations returned

### SK-TEST4 — PDF Indexing Pipeline Test
Upload a sample PDF, register it in Impala with `status = 'NEW'`, run polling job, verify `status = 'INDEXED'` in Impala and vector searchable in Qdrant.
