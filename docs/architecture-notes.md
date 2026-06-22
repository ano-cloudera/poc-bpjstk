# Architecture Notes
## Cloudera AI Workbench PoC — ML Forecasting + LLM RAG Chatbot

This document explains the key architecture decisions made for this PoC and the
rationale behind them. It is a living document — update it as implementation
decisions are made during each phase.

---

## Component Map

```
Business User
    |
    v
Open WebUI (CAI Application)          <-- Single user entry point. No other UI.
    |
    v
MCP / OpenAPI Tool Server (CAI Application)   <-- All business logic lives here.
    |
    +-- get_forecast_result --------> Impala: ml_serving.workforce_forecast_result
    |                              -> ML Forecasting Model Endpoint (CAI Model Deployment, CPU)
    |
    +-- search_regulation ----------> Qdrant (CAI Application, GPU for embedding query)
    |                              -> Impala: rag_meta.pdf_chunk_registry (metadata enrichment)
    |                              -> LLM Endpoint (CAI Model Deployment, GPU L40S)
    |
    +-- answer_forecast_with -------> Forecast Tool (internal call)
        _regulation_context        -> RAG Tool (internal call)
                                   -> LLM Endpoint (CAI Model Deployment, GPU L40S)
```

---

## CAI Component Assignments

| Workload | CAI Component Type | GPU? |
|---|---|---|
| ML preprocessing, transformation, feature engineering | CAI Job | No |
| ML training (classical: Prophet, LightGBM) | CAI Job | No |
| ML evaluation, scoring, publishing | CAI Job | No |
| PDF polling, parsing, chunking | CAI Job | No |
| PDF embedding (generating vectors) | CAI Job → calls GPU embedding endpoint | Via endpoint |
| PDF vector upsert to Qdrant | CAI Job | No |
| ML Forecasting Model Endpoint | CAI Model Deployment | No |
| LLM inference endpoint | CAI Model Deployment | Yes (L40S) |
| Embedding model endpoint | CAI Model Deployment | Yes (L40S) |
| Open WebUI chat interface | CAI Application | No |
| MCP/OpenAPI Tool Server | CAI Application | No |
| Qdrant vector database | CAI Application | No |
| SQLite session memory | CAI Application | No |
| EDA, debugging, development | CAI Session/Notebook | No |

---

## Data Storage Assignment

| Data | Storage |
|---|---|
| Raw operational time series | Impala: `ml_raw.operational_timeseries` |
| Cleaned/curated daily aggregates | Impala: `ml_curated.workforce_daily_agg` |
| Engineered features | Impala: `ml_feature.workforce_feature_store` |
| Published forecast results | Impala: `ml_serving.workforce_forecast_result` |
| PDF file binaries | File storage (`FILE_STORAGE_PATH`) |
| PDF document metadata | Impala: `rag_meta.pdf_document_registry` |
| PDF chunk text and metadata | Impala: `rag_meta.pdf_chunk_registry` |
| Qdrant indexing status | Impala: `rag_meta.vector_index_status` |
| Tool call audit log | Impala: `rag_meta.tool_call_audit` |
| Document embeddings (vectors) | Qdrant collection (`QDRANT_COLLECTION`) |
| Chat session history | SQLite (`SQLITE_DB_PATH`) |
| Model artifacts | CAI Project file storage (via MLflow artifact path) |
| Experiment metrics and params | CAI Experiments (MLflow-compatible) |

---

## PDF Indexing State Machine

New PDFs are registered in `rag_meta.pdf_document_registry` with `status = 'NEW'`
by an operator or an admin script. The polling job (scheduled CAI Job) drives
all state transitions:

```
NEW
 |
 v (polling job marks PROCESSING)
PROCESSING
 |
 +-- PDF Parsing Job: extract text, preserve page metadata
 |
 +-- Chunking Job: split into chunks, write to pdf_chunk_registry
 |
 +-- Embedding Job: generate vectors for each chunk (GPU endpoint)
 |
 +-- Vector Upsert Job: upsert to Qdrant, update vector_id in Impala
 |
 v
INDEXED (document is now searchable via RAG Tool)

On any failure: status -> ERROR, error_message written to registry row.
Polling job skips documents unless status = 'NEW'.
To retry a failed document: reset status to 'NEW' manually.
```

**Key rule (rules.md R7):** Do not use native event-based CAI triggers.
The polling job checks for `status = 'NEW'` on a schedule.

---

## Tool Calling Flow

Open WebUI does not contain business logic. It uses tool calling (via MCP or
OpenAPI Tool Server registration) to invoke the three core tools:

### Forecast Tool (`get_forecast_result`)
1. Query `ml_serving.workforce_forecast_result` for matching `unit_id` + date range
2. If cached result exists → return it (source = "impala")
3. If not found or fresh prediction requested → call `ML_FORECAST_ENDPOINT_URL`
4. Write audit row to `rag_meta.tool_call_audit`

### RAG Tool (`search_regulation`)
1. Embed the query (GPU endpoint or local CPU fallback)
2. Semantic search in Qdrant → retrieve top-k chunk IDs
3. Enrich chunk metadata from `rag_meta.pdf_chunk_registry` and `pdf_document_registry`
4. Call LLM endpoint with retrieved chunks as context
5. Return answer + citations (document_name, page_number, section_name)
6. Write audit row

### Combined Tool (`answer_forecast_with_regulation_context`)
1. Call Forecast Tool internally → get `forecast_context`
2. Call RAG Tool internally → get `regulatory_context` chunks
3. Compose unified prompt with both contexts
4. Call LLM endpoint once
5. Return answer + forecast_context + citations
6. Write audit row

---

## GPU Usage

Only two CAI Model Deployment endpoints use GPU (NVIDIA L40S):
- **LLM inference endpoint** — generates all natural language answers
- **Embedding model endpoint** — generates chunk and query vectors

All other components (jobs, tool server, Qdrant app, Open WebUI) run on CPU.
Requesting GPU for any other component wastes expensive L40S capacity.

---

## Out of Scope for PoC

The following are explicitly NOT implemented in this PoC (rules.md R22):
- Production HA or enterprise backup/restore
- Event-driven ingestion (no Kafka, no filesystem watchers)
- Multi-tenant access control per document
- Full CI/CD pipeline
- Enterprise observability (Prometheus, Grafana, alerting)
- LLM fine-tuning
- Human feedback loop
- Advanced agentic workflows beyond the three defined tools

---

## Implementation Phases

| Phase | Scope | Skills |
|---|---|---|
| 1 — Foundation | Impala schema, config, repo structure, env setup | SK-F1 to SK-F4 |
| 2 — ML Lane | All ML jobs + forecasting model endpoint | SK-ML1 to SK-ML6 |
| 3 — RAG Lane | Qdrant + all PDF indexing jobs | SK-RAG1 to SK-RAG6 |
| 4 — Tool Calling | Tool Server + three tools + Open WebUI wiring | SK-TS1 to SK-TS4, SK-APP1 |
| 5 — Demo and UAT | Three demo scenarios validated end to end | SK-TEST1 to SK-TEST4 |
