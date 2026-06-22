# BPJSTK — Project State Log

Dokumen ini mencatat status implementasi, keputusan teknis, dan ringkasan
conversation per sesi kerja. Update setiap kali ada perubahan signifikan.

---

## Status Komponen (Last Updated: 2026-06-18)

### CAI Applications

| Application | Entry Script (CAI Script field) | Status |
|---|---|---|
| `bpjstk-llm` | `bpjstk/cai/llm/llm_entry.py` | ✅ Script selesai — belum di-deploy ke CAI |
| `bpjstk-tool-server` | `bpjstk/cai/tool_server/tool_server_entry.py` | ✅ Script selesai — belum di-deploy ke CAI |
| `bpjstk-qdrant` | `bpjstk/cai/qdrant/qdrant_entry.py` | ✅ Script selesai — belum di-deploy ke CAI |
| `bpjstk-openwebui` | `bpjstk/cai/openwebui/openwebui_entry.py` | ✅ Script selesai — belum di-deploy ke CAI |
| `bpjstk-pdf-indexing` | `bpjstk/cai/pdf_indexing/pdf_indexing_entry.py` | ✅ Script selesai + upload endpoint `POST /upload` — belum di-deploy ke CAI |

### CAI Jobs

| Job | Script | Status |
|---|---|---|
| ML Preprocess | `jobs/ml_preprocess_job.py` | ✅ Selesai |
| ML Transform | `jobs/ml_transform_job.py` | ✅ Selesai |
| ML Training | `jobs/ml_training_job.py` | ✅ Selesai |
| ML Evaluation | `jobs/ml_evaluation_job.py` | ✅ Selesai |
| ML Scoring | `jobs/ml_scoring_job.py` | ✅ Selesai |
| PDF Indexing (one-shot) | `jobs/pdf_indexing_job.py` | ✅ Selesai |

### Tool Server — Routers & Services

| Komponen | File | Status |
|---|---|---|
| Forecast Tool | `src/tools/forecast_tool/service.py` | ✅ Real implementation (Impala + ML endpoint fallback) |
| RAG Tool | `src/tools/rag_tool/service.py` | ✅ Real implementation (Qdrant + LLM) |
| Combined Tool | `src/tools/combined_tool/service.py` | ✅ Real implementation |
| **Orchestrator** | `src/tools/orchestrator/service.py` | ✅ Selesai — intent classification + routing + guardrails |
| Orchestrator Router | `src/apps/tool_server/routers/orchestrate.py` | ✅ Selesai |
| Forecast Router | `src/apps/tool_server/routers/forecast.py` | ✅ Selesai |
| RAG Router | `src/apps/tool_server/routers/rag.py` | ✅ Selesai |
| Combined Router | `src/apps/tool_server/routers/combined.py` | ✅ Selesai |
| **Guardrails** | `src/guardrails/service.py` | ✅ Selesai — 4 heuristic layers + PII redaction |

### ML Pipeline

| Komponen | File | Status |
|---|---|---|
| Preprocess | `src/ml/preprocess/service.py` | ✅ Selesai |
| Transform | `src/ml/transform/service.py` | ✅ Selesai |
| Train | `src/ml/train/service.py` | ✅ Selesai |
| Evaluate | `src/ml/evaluate/service.py` | ✅ Selesai |
| Score | `src/ml/score/service.py` | ✅ Selesai |
| Serving Model | `src/ml/serving/model.py` | ✅ Selesai |
| Serving Predict | `src/ml/serving/predict.py` | ✅ Selesai |

### RAG Pipeline

| Komponen | File | Status |
|---|---|---|
| PDF Parser | `src/rag/pdf_parser/service.py` | ✅ Selesai |
| Chunking | `src/rag/chunking/service.py` | ✅ Selesai |
| Embedding | `src/rag/embedding/service.py` | ✅ Selesai |
| Qdrant Client | `src/rag/indexing/qdrant_client.py` | ✅ Selesai |
| Indexing | `src/rag/indexing/service.py` | ✅ Selesai |
| Retrieval | `src/rag/retrieval/service.py` | ✅ Selesai |

### Infrastructure & Config

| Komponen | File | Status |
|---|---|---|
| Settings | `src/config/settings.py` | ✅ Selesai |
| Impala Client | `src/impala/client.py` | ✅ Selesai |
| Impala Repository | `src/impala/repository.py` | ✅ Selesai |
| SQL Schema ML | `sql/001_create_ml_schema.sql` | ✅ Selesai |
| SQL Schema RAG | `sql/002_create_rag_schema.sql` | ✅ Selesai |
| Schema Init Script | `scripts/init_impala_schema.py` | ✅ Selesai |
| **Model Download Script** | `scripts/download_model.py` | ✅ Selesai |
| **vLLM Deps Script** | `scripts/install_vllm_deps.sh` | ✅ Selesai |
| **CSV Loader Script** | `scripts/load_csv_to_impala.py` | ✅ Selesai — flexible mapping + validation |
| .env.example | `.env.example` | ✅ Updated — Qwen3 + bge-m3 config |

### Documentation

| Dokumen | File | Status |
|---|---|---|
| Architecture Notes | `docs/architecture-notes.md` | ✅ Selesai |
| CAI Deployment Guide | `docs/CAI_DEPLOYMENT_GUIDE.md` | ✅ Selesai |
| Port Reference | `docs/port_reference.md` | ✅ Selesai |
| Open WebUI System Prompt | `docs/openwebui_system_prompt.md` | ✅ Selesai |
| Architecture Diagram | `docs/assets/architectures.png` | ✅ Tersedia |
| **Project State** | `docs/project_state.md` | ✅ File ini |

---

## Deployment Checklist (Urutan Deploy ke CAI)

- [ ] **Step 0** — Kumpulkan credentials: Impala host, user/pass, Qwen API key, HF token (opsional)
- [ ] **Step A** — Clone repo ke CAI Workbench session
- [ ] **Step B** — `python3 scripts/download_model.py` — download Qwen + embedding (~9.6 GB)
- [ ] **Step C** — `bash scripts/install_vllm_deps.sh` — pre-install vLLM ke `/home/cdsw/.vllm_deps`
- [ ] **Step D** — `python3 scripts/init_impala_schema.py` — buat semua tabel Impala
- [ ] **APP 1** — Deploy `bpjstk-qdrant` → catat URL → set `QDRANT_URL`
- [ ] **APP 2** — Deploy `bpjstk-llm` (GPU) → catat URL → set `LLM_ENDPOINT_URL` + `LLM_ENDPOINT_API_KEY`
- [ ] **APP 3** — Deploy `bpjstk-tool-server` → set semua env vars → catat URL
- [ ] **APP 4** — Deploy `bpjstk-pdf-indexing` → set env vars
- [ ] **APP 5** — Deploy `bpjstk-openwebui` → set `TOOL_SERVER_BASE_URL` → register tool `answer_question`
- [ ] **Jobs** — Jalankan ML pipeline jobs (preprocess → transform → train → evaluate → score)
- [ ] **Data** — Customer kirim CSV → jalankan `python3 scripts/load_csv_to_impala.py <file.csv> --dry-run` dulu lalu tanpa `--dry-run`
- [ ] **PDF** — Upload PDF peraturan via `curl -X POST http://<bpjstk-pdf-indexing-url>/upload -F "file=@Peraturan.pdf" -F "category=operasional"`
- [ ] **Verify** — Cek PDF Indexing log → tunggu status INDEXED di Impala → test chat di Open WebUI

---

## Conversation Log

### Sesi 2026-06-17 — Foundation + ML + RAG + Tool Server

**Yang dikerjakan:**
- Buat Impala schema (ML + RAG tables)
- Implementasi `src/config/settings.py` dengan pydantic-settings
- Implementasi `src/impala/repository.py` semua domain queries
- Implementasi Forecast Tool real (Impala cache + ML endpoint fallback)
- Implementasi ML pipeline lengkap (5 jobs + 5 services + serving endpoint)
- Implementasi RAG pipeline lengkap (pdf parser, chunking, embedding, indexing, retrieval)
- Implementasi RAG Tool real (Qdrant + LLM)
- Implementasi Combined Tool real (Forecast + RAG + LLM synthesis)

**Keputusan teknis:**
- Pakai Prophet + LightGBM sebagai baseline forecasting model
- Walk-forward evaluation untuk time series (tidak random split)
- Three-write atomicity untuk indexing (chunk → vector_id → INDEXED)
- `answer=None` rule: RAG tool tidak boleh hallucinate jika tidak ada context

---

### Sesi 2026-06-18 — CAI Entry Points + Orchestrator + Documentation

**Yang dikerjakan:**
- Buat 4 CAI Application entry scripts: `tool_server_entry.py`, `qdrant_entry.py`, `openwebui_entry.py`, `pdf_indexing_entry.py`
- Buat `llm_entry.py` untuk Qwen via vLLM (GPU Application)
- Buat Orchestrator: `src/tools/orchestrator/service.py` + `schemas.py` + router
- Update `src/apps/tool_server/main.py` register orchestrator router
- Buat `docs/CAI_DEPLOYMENT_GUIDE.md`
- Buat `docs/port_reference.md`
- Buat `docs/openwebui_system_prompt.md`
- Buat `scripts/download_model.py` (support `--model llm-14b|llm-32b|llm-all|embedding|all|--list`)
- Buat `scripts/install_vllm_deps.sh` (vLLM 0.7.3 + torch 2.5.1 + transformers 4.51.3)
- Update `.env.example` dengan model Qwen3 + bge-m3

**Keputusan teknis:**
- Model LLM dev: `Qwen/Qwen3-14B` (~9 GB download, ~12 GB VRAM)
- Model LLM demo: `Qwen/Qwen3-32B` (~20 GB download, ~24 GB VRAM) — L40S 48 GB headroom
- Model Embedding: `BAAI/bge-m3` (dim=1024, CPU, multilingual termasuk Bahasa Indonesia)
- `QDRANT_VECTOR_DIM=1024` — sesuai output dim bge-m3 (sebelumnya 768 untuk multilingual-e5-base)
- `QWEN_MAX_MODEL_LEN=8192` — headroom L40S memungkinkan naik dari 4096
- vLLM deps **harus** pre-install ke `/home/cdsw/.vllm_deps` via Workbench session — tidak bisa install inside Application (OOM exit 137)
- Orchestrator: LLM classify intent (fast), route ke Forecast/RAG/Combined — keyword fallback jika LLM belum tersedia
- Open WebUI hanya register 1 tool: `answer_question` — semua routing di server side
- `VLLM_USE_FLASHINFER_SAMPLER=0` wajib — nvcc tidak tersedia di CAI runtime

**Pending / belum dikerjakan:**
- Actual deployment ke CAI environment (menunggu akses)
- Test end-to-end dengan data BPJSTK yang sebenarnya
- CAI Experiments / MLflow tracking belum diimplementasi eksplisit di jobs
- Embedding Application (jika butuh dedicated GPU embedding endpoint)

---

### Sesi 2026-06-18 (lanjutan) — Guardrails + Folder Restructuring + Model Update

**Yang dikerjakan:**
- **Refactor `cai/`** — dipecah menjadi per-app subdirectory:
  - `cai/llm/llm_entry.py`
  - `cai/tool_server/tool_server_entry.py`
  - `cai/qdrant/qdrant_entry.py`
  - `cai/openwebui/openwebui_entry.py`
  - `cai/pdf_indexing/pdf_indexing_entry.py`
- **Update `scripts/download_model.py`** — model registry pattern, CLI `--model` flag, support `llm-14b|llm-32b|llm-all|embedding|all|--list`
- **Buat `src/guardrails/service.py`** — guardrails untuk domain BPJSTK (ketenagakerjaan)
- **Wire guardrails ke Orchestrator** — `screen_question()` sebelum routing, `protect_answer_text()` setelah LLM answer
- **Update `src/tools/orchestrator/schemas.py`** — tambah `'blocked'` ke status field
- **Update `src/config/settings.py`** — `qdrant_vector_dim` default 1024 (sesuai bge-m3)
- **Update `.env.example`** — model Qwen3-14B/32B, embedding bge-m3, QDRANT_VECTOR_DIM=1024
- **Update `.gitignore`** — tambah `.cache/`, `.vllm_deps/`, `qdrant_storage/`, `pdf_storage/`, `.open_webui/`
- **Hapus empty stubs** — `src/apps/memory/__init__.py`, `src/apps/openwebui/__init__.py`, `src/apps/qdrant/__init__.py`
- **Pindah `docs/assets/`** — architecture diagram ke `docs/assets/architectures.png`

**Keputusan teknis:**
- Guardrails 2-layer: heuristic (regex, always-on, zero latency) + remote endpoint (opsional, fail-open)
- 4 heuristic check categories: `prompt_injection`, `sensitive_pii`, `out_of_scope`, `toxic_language`
- `_PII_AGGREGATE_ALLOW_PATTERNS` — whitelist pertanyaan agregat ("berapa jumlah karyawan unit X?") agar tidak diblock oleh PII check
- PII redaction pada LLM answer: email, NIK (16 digit), NIP (18 digit), nomor telepon Indonesia
- `cai/` per-app subfoldering → CAI Script field wajib pakai full path: `bpjstk/cai/<app>/<app>_entry.py`
- Model final: Qwen3-14B (dev) + Qwen3-32B (demo) + bge-m3 (embedding, CPU)

**Pending / belum dikerjakan:**
- Actual deployment ke CAI environment (menunggu akses)
- Test guardrails dengan prompt adversarial nyata
- Test end-to-end dengan data BPJSTK yang sebenarnya

---

### Sesi 2026-06-18 (lanjutan 2) — CSV Loader + PDF Upload Endpoint

**Yang dikerjakan:**
- **Buat `scripts/load_csv_to_impala.py`** — flexible CSV loader untuk data operasional dari customer
  - Auto-detect kolom via alias umum Bahasa Indonesia (`tanggal`, `kode_unit`, `jumlah_aktif`, dll.)
  - Interactive mapping untuk kolom yang tidak terdeteksi otomatis
  - Pre-specify mapping via `--map unit_id=kode_unit` (untuk automation)
  - Validasi tipe data, tanggal, nilai negatif — report per baris sebelum nulis
  - Support format tanggal custom (`--date-format "%d/%m/%Y"`)
  - Batch INSERT ke Impala (default 200 baris/batch)
  - `--dry-run` untuk preview tanpa nulis
- **Update `cai/pdf_indexing/pdf_indexing_entry.py`** — tambah `POST /upload` endpoint
  - Terima `multipart/form-data`: field `file` (PDF), `category` (opsional), `version` (opsional)
  - Simpan file ke `FILE_STORAGE_PATH`, register ke `rag_meta.pdf_document_registry` status `NEW`
  - Background indexing loop otomatis pick up dokumen baru setiap `POLL_INTERVAL_SECONDS`
  - Max 50 MB, hanya terima `.pdf`
  - `GET /health` tetap ada untuk CAI health probe
  - Menggunakan stdlib `email` module untuk multipart parsing — tidak butuh deps tambahan

**Keputusan teknis:**
- CSV loader tidak asumsi nama kolom — selalu auto-detect + tanya user jika tidak match
- PDF upload endpoint pakai stdlib only untuk multipart parsing (menghindari tambah dep `python-multipart`)
- Upload endpoint register dokumen dengan status `NEW` → indexing loop yang handle async processing
- `FILE_STORAGE_PATH` (env var) dipakai sebagai root simpan PDF — harus sama antara PDF Indexing App dan Tool Server

**Pending / belum dikerjakan:**
- Menunggu CSV data dari customer untuk test `load_csv_to_impala.py`
- Menunggu PDF peraturan dari customer untuk test upload endpoint
- Actual deployment ke CAI environment (menunggu akses)
- Test end-to-end dengan data BPJSTK yang sebenarnya

---

## Model yang Digunakan

| Peran | Model | HF Token? | Download | VRAM |
|---|---|---|---|---|
| LLM (dev/testing) | `Qwen/Qwen3-14B` | ❌ Tidak perlu | ~9 GB | ~12 GB |
| LLM (demo/stakeholder) | `Qwen/Qwen3-32B` | ❌ Tidak perlu | ~20 GB | ~24 GB |
| Embedding (query + chunk) | `BAAI/bge-m3` | ❌ Tidak perlu | ~2.3 GB | CPU |

**GPU target:** NVIDIA L40S (48 GB VRAM) — bisa jalankan Qwen3-32B + bge-m3 sekaligus.

Ganti model LLM via env var `QWEN_MODEL` di LLM Application — tidak perlu ubah kode.

---

## Rules & Constraints (ringkasan dari rules.md)

| Rule | Isi |
|---|---|
| R2 | Open WebUI tidak boleh query backend langsung — semua lewat Tool Server |
| R5 | Qdrant adalah satu-satunya vector store |
| R8 | GPU hanya untuk LLM inference dan embedding — semua komponen lain CPU |
| R9 | Tidak ada hardcoded credentials — semua dari env vars via `get_settings()` |
| R13 | `answer=None` jika RAG tidak menemukan context — tidak boleh hallucinate |
| R14 | Forecast Tool: cek Impala cache dulu, fallback ke ML endpoint jika miss |
| R15 | Combined Tool reuse Forecast + RAG service functions — tidak duplikasi logic |
| R16 | Semua tool call tulis audit ke `rag_meta.tool_call_audit` (best-effort) |
| R18 | Three-write atomicity: chunk → vector_id → INDEXED |
| R22 | PoC scope: tidak ada HA, Kafka, multi-tenant, CI/CD, atau fine-tuning |
