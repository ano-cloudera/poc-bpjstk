# Rules — Cloudera AI Workbench PoC
## ML Forecasting + LLM RAG Chatbot

This file defines the non-negotiable rules a coding agent must follow when implementing this PoC.
Every rule is grounded in the BRD, the architecture decisions, or platform constraints.

---

## R1 — Open WebUI is the Only User Entry Point

The user MUST interact exclusively through Open WebUI. Do not build any additional user-facing interface, direct API endpoint for users, or CLI that substitutes for Open WebUI.

All user-visible responses (forecast answers, regulation answers, combined answers) MUST surface through Open WebUI chat.

---

## R2 — Tool Calling Is the Only Integration Pattern Between Open WebUI and Backend

Open WebUI calls backend capabilities exclusively through tool calling via MCP or OpenAPI Tool Server. Never call Impala, Qdrant, or ML endpoints directly from Open WebUI configuration or scripts. All business logic lives in the Tool Server.

---

## R3 — Impala Is the Single Tabular Store

All tabular data — raw operational data, curated data, feature store, forecast results, PDF metadata, chunk metadata, vector index status, and audit logs — MUST be stored in Impala. Do not use local files, SQLite, or any other database as a substitute for tabular storage. SQLite is reserved exclusively for lightweight chat session memory.

---

## R4 — PDF Binary Files Are Stored in File Storage, Not in Impala

Raw PDF files are stored in the configured file storage path (`FILE_STORAGE_PATH`). Impala stores only the file path, metadata, and indexing status. Never store PDF binary content in Impala columns.

---

## R5 — Qdrant Is the Only Vector Store

All document embeddings are upserted into Qdrant. Never use Impala, SQLite, or in-memory lists as a vector store. Qdrant runs as a dedicated CAI Application with its own lifecycle.

---

## R6 — CAI Jobs Handle All Batch and Pipeline Work

Every pipeline step — preprocessing, transformation, feature engineering, training, evaluation, scoring, PDF polling, PDF parsing, chunking, embedding, and vector upsert — MUST run as a CAI Job. Do not embed pipeline logic inside CAI Applications or Sessions for production pipeline execution.

---

## R7 — Use Scheduled Polling for New PDF Detection, Not Event Triggers

The PDF Watcher / Polling Job detects new documents by querying `rag_meta.pdf_document_registry` for rows where `status = 'NEW'`. Do not implement or assume native event-based triggers (filesystem watchers, Kafka consumers, or webhook callbacks) for PDF detection in this PoC.

Polling interval: configure as a CAI Job schedule (e.g., every N minutes).

---

## R8 — GPU (NVIDIA L40S) Is Reserved for LLM Inference, Embedding, and Optional Reranking Only

Only the following workloads may request GPU resources:
- LLM Model Deployment endpoint (inference)
- Embedding model endpoint (generating chunk and query embeddings)
- Optional reranking model

All other workloads — preprocessing, transformation, feature engineering, classical model training, PDF parsing, chunking, Impala queries, metadata updates, polling jobs — MUST run on CPU. Do not request GPU for any CPU-appropriate task.

---

## R9 — No Hardcoded Credentials or Secrets

Never hardcode credentials, passwords, tokens, or connection strings in source code. All secrets and connection parameters MUST be read from environment variables at runtime. Provide an `.env.example` file with all required variable names but no real values.

---

## R10 — Each CAI Component Has a Single Responsibility

Enforce component boundaries as defined in the BRD:

| Component | Responsibility |
|---|---|
| CAI Jobs | Batch pipeline execution only |
| CAI Experiments | Model parameter, metric, and artifact tracking only |
| CAI Model Deployment | ML and LLM inference endpoints only |
| CAI Applications | Long-running services: Open WebUI, Tool Server, Qdrant, Memory |
| CAI Sessions | Development, debugging, and EDA only — not production pipelines |

Do not run pipeline logic inside a CAI Application. Do not run long-running services inside a CAI Job.

---

## R11 — Every Job Must Log Structured Status Information

Every CAI Job script MUST log:
- Status (SUCCESS or ERROR)
- Input row or document count
- Output row or document count
- Processing duration in seconds
- Artifact path (if model training or evaluation job)
- Error message and traceback (if status is ERROR)

Use Python `logging` module with level controlled by `LOG_LEVEL` env var.

---

## R12 — Model Training Must Be Reproducible

Every training run MUST log the following to CAI Experiments:
- `experiment_id`, `run_id`
- `model_name`, `model_version`
- `feature_set_version`
- `train_start_date`, `train_end_date`
- `evaluation_period`
- All metric results (MAE, RMSE, MAPE, training duration)
- `artifact_path`

The combination of versioned code + versioned parameters + data date range + feature set version MUST uniquely identify a run.

---

## R13 — RAG Answers Must Be Grounded in Retrieved Context

When the RAG Tool or Combined Tool generates an answer via the LLM endpoint:
- The answer MUST be based on the retrieved document chunks injected into the prompt
- If no relevant chunks are retrieved from Qdrant, the system MUST return a response stating that supporting context was not found — never hallucinate a regulation answer without retrieved context
- Every RAG answer MUST include document citations: `document_name`, `page_number`, `section_name`

---

## R14 — Forecast Tool Must Prefer Impala Cache Before Calling the ML Endpoint

Default behavior for `get_forecast_result`:
1. First, query `ml_serving.workforce_forecast_result` in Impala for existing forecast results matching the requested `unit_id` and date range
2. Only call the ML Forecasting Model Endpoint if:
   - No result exists in Impala for the requested period, OR
   - The user explicitly requests a fresh prediction

This avoids unnecessary GPU/model endpoint calls for questions about already-published forecasts.

---

## R15 — Combined Tool Must Call Forecast Tool and RAG Tool Internally

The `answer_forecast_with_regulation_context` Combined Tool MUST:
1. Call the Forecast Tool to get `forecast_context`
2. Call the RAG Tool to get `regulatory_context` chunks
3. Compose a unified prompt with both contexts
4. Call the LLM endpoint once with the combined context
5. Return: `answer`, `forecast_context`, and `citations`

Do not duplicate Impala query or Qdrant query logic directly in the Combined Tool — reuse Forecast Tool and RAG Tool functions.

---

## R16 — Tool Calls Must Be Audited in Impala

Every call to Forecast Tool, RAG Tool, and Combined Tool MUST write an audit row to `rag_meta.tool_call_audit` with:
- `request_id` (UUID generated per call)
- `user_id` (from Open WebUI session if available, else `"anonymous"`)
- `tool_name`
- `question` (user's original question, truncated if needed)
- `status` (SUCCESS or ERROR)
- `response_time_ms`
- `created_at`

---

## R17 — PDF Indexing State Machine Must Be Enforced

PDF documents progress through a strict state machine:

```
NEW → PROCESSING → [PARSED] → [CHUNKED] → [EMBEDDED] → INDEXED
                 ↘ ERROR (at any step)
```

- The Polling Job sets `NEW → PROCESSING`
- Each downstream job updates status as it completes its step
- On failure, set `status = 'ERROR'` and write `error_message`
- The polling job MUST NOT re-process a document unless its status is explicitly reset to `NEW`

---

## R18 — Vector Upsert Must Update Impala Chunk Registry

After a successful Qdrant upsert:
1. Update `vector_id` in `rag_meta.pdf_chunk_registry` for each upserted chunk
2. Insert a row in `rag_meta.vector_index_status` with `status = 'INDEXED'`
3. Update `rag_meta.pdf_document_registry` status to `INDEXED`

These three writes constitute an atomic completion step. If any write fails, set the document status to `ERROR`.

---

## R19 — Qdrant Payload Must Include Filterable Metadata

Every Qdrant point payload MUST include:
- `document_id`
- `document_version`
- `chunk_id`
- `page_number`
- `section_name`
- `category`

This enables filtered semantic search (e.g., filter by `category = "operasional"` or `document_id`).

---

## R20 — SQLite Memory Is Lightweight Only

SQLite session store (`src/apps/memory/`) MUST NOT be used for:
- Storing embeddings
- Storing large documents or binary data
- High-concurrency production workloads
- Replacing Impala for any tabular business data

It is scoped to: chat session records and lightweight conversation history for Open WebUI continuity.

---

## R21 — Separate ML Lane and RAG Lane Code Paths

The ML forecasting lane and the RAG/LLM lane MUST be kept in separate module directories (`src/ml/` and `src/rag/`). Do not share pipeline logic between the two lanes. They integrate only through the Tool Server layer (`src/tools/`).

---

## R22 — Do Not Over-Engineer for Out-of-Scope Requirements

The following are explicitly out of scope for this PoC. Do not implement them:
- Production HA (high availability) setup
- Enterprise vector database backup and restore
- Event-driven ingestion beyond scheduled polling
- Multi-tenant access model
- Full CI/CD automation
- Full enterprise observability stack (no Prometheus, Grafana, etc.)
- Human feedback learning loop
- LLM fine-tuning
- Advanced access control per document
- Advanced agentic workflows beyond Forecast, RAG, and Combined tools

Prioritize clarity and demonstrability over production hardening.

---

## R23 — Follow BRD Implementation Priority Order

Implement in this sequence:
1. **Phase 1 (Foundation):** Impala schema, env config, repo structure, Open WebUI skeleton, Tool Server skeleton
2. **Phase 2 (ML Lane):** Preprocessing → Transformation → Training → Evaluation → Scoring → Forecast endpoint
3. **Phase 3 (RAG Lane):** Qdrant app → PDF registry → Parsing → Chunking → Embedding → Vector upsert
4. **Phase 4 (Tool Calling):** Forecast Tool → RAG Tool → Combined Tool → Connect Open WebUI → Validate flows
5. **Phase 5 (Demo):** Test all three question types, validate answer grounding, prepare demo scenario

Do not begin a later phase before the previous phase's core deliverables are functional.

---

## R24 — Demo Must Cover All Three Question Types

The final demo MUST demonstrate:

1. **Forecasting question:** "Berapa prediksi tenaga kerja aktif minggu depan untuk unit OPS001?"
   - Open WebUI → Forecast Tool → Impala or ML endpoint → answer displayed

2. **Regulation RAG question:** "Apa aturan operasional terkait penyesuaian tenaga kerja saat demand meningkat?"
   - Open WebUI → RAG Tool → Qdrant → LLM endpoint → answer with document citations

3. **Combined question:** "Kalau prediksi tenaga kerja aktif minggu depan naik, aturan apa yang perlu diperhatikan?"
   - Open WebUI → Combined Tool → Forecast + RAG → LLM endpoint → grounded answer with forecast context and regulation citations

The demo must show the full data-to-model-to-chatbot flow end to end.
