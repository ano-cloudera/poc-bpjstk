# BPJSTK — Port Reference for CDSW / CAI

## Penting: Cara Kerja Port di CAI Applications

Di Cloudera AI Workbench, setiap Application **tidak boleh pilih port sendiri**.
CAI menginjeksi port via environment variable `CDSW_APP_PORT` secara otomatis.
Semua `*_entry.py` sudah membaca `CDSW_APP_PORT` terlebih dahulu — nilai default
di bawah hanya berlaku untuk local development, bukan di CAI.

```
resolve_port():
  1. Baca CDSW_APP_PORT  ← CAI inject otomatis, selalu dipakai di CAI
  2. Baca PORT           ← fallback untuk container environment lain
  3. Pakai default       ← hanya untuk local dev
```

---

## CAI Applications — Port yang Di-assign CAI

| CAI Application | Entry Script | Default Local Port | Protocol | Keterangan |
|---|---|---|---|---|
| `bpjstk-tool-server` | `tool_server_entry.py` | `8000` | HTTP | FastAPI + uvicorn. Di CAI: pakai `CDSW_APP_PORT` |
| `bpjstk-openwebui` | `openwebui_entry.py` | `8080` | HTTP | Open WebUI chat interface. Di CAI: pakai `CDSW_APP_PORT` |
| `bpjstk-qdrant` | `qdrant_entry.py` | `6333` | HTTP | Qdrant REST API. Di CAI: pakai `CDSW_APP_PORT` |
| `bpjstk-pdf-indexing` | `pdf_indexing_entry.py` | `8099` | HTTP | Health probe only (indexing loop di background thread). Di CAI: pakai `CDSW_APP_PORT` |

> Di CAI, semua Application mendapat URL publik `https://<app-name>.<cai-domain>` — port 443 dari sisi user. Port internal di-assign CAI secara otomatis dan tidak perlu dikonfigurasi manual.

---

## Qdrant Internal Ports

Qdrant menjalankan dua port secara internal:

| Port | Protocol | Fungsi | Dikonfigurasi Via |
|---|---|---|---|
| `CDSW_APP_PORT` (default: `6333`) | HTTP / REST | Qdrant REST API — dipakai oleh Tool Server dan PDF Indexing App | `QDRANT__SERVICE__HTTP_PORT` env var |
| `6334` | gRPC | Qdrant gRPC API — tidak dipakai di PoC ini | `QDRANT__SERVICE__GRPC_PORT` env var |

> gRPC port (6334) tidak perlu di-expose di CAI karena `qdrant-client` Python
> di project ini menggunakan REST (HTTP). Port ini di-set di `qdrant_entry.py`
> hanya untuk kelengkapan konfigurasi Qdrant binary.

---

## External Services — Port yang Perlu Dibuka di Firewall / Network

Ini adalah port ke sistem **di luar** CAI yang perlu diakses dari dalam CAI Applications dan Jobs:

| Service | Default Port | Protocol | Auth | Diakses Oleh |
|---|---|---|---|---|
| Impala HiveServer2 | `21050` | TCP (Thrift) | LDAP / Kerberos / Plain | Tool Server, PDF Indexing App, semua CAI Jobs |
| Impala HiveServer2 (SSL) | `21051` | TCP (Thrift + TLS) | Kerberos | Opsional — jika `IMPALA_AUTH_MODE=kerberos` |

> Port Impala harus dibuka dari subnet CAI ke Impala coordinator node.
> Koordinasikan dengan tim infra/networking sebelum deployment.

---

## CAI Model Deployments — Port Internal CAI

CAI Model Deployments mendapat URL via CAI — port tidak dikonfigurasi manual.
Endpoint URL di-set ke environment variable Tool Server setelah deployment.

| Model Deployment | Env Var di Tool Server | Contoh URL |
|---|---|---|
| ML Forecasting Endpoint | `ML_FORECAST_ENDPOINT_URL` | `https://<model-deploy>.<cai-domain>/predict` |
| LLM Endpoint | `LLM_ENDPOINT_URL` | `https://<llm-deploy>.<cai-domain>/v1` |
| Embedding Endpoint | `EMBEDDING_ENDPOINT_URL` | `https://<emb-deploy>.<cai-domain>/embed` |

---

## Checklist Firewall untuk Tim Networking

Berikut adalah permintaan pembukaan port yang perlu disiapkan sebelum go-live:

```
Dari:  CAI Project subnet (tanyakan ke tim CAI admin untuk CIDR range)
Ke:    Impala coordinator node
Port:  21050/tcp  (atau 21051/tcp jika kerberos + SSL)
Proto: TCP
Arah:  Outbound dari CAI, Inbound ke Impala
```

Antar-Application di dalam satu CAI Project sudah bisa saling akses via
HTTPS URL publik — tidak ada konfigurasi firewall tambahan yang dibutuhkan
untuk komunikasi Tool Server ↔ Qdrant ↔ Open WebUI di dalam CAI.

---

## Quick Reference — Local Development

Untuk menjalankan di local (bukan CAI), gunakan port berikut:

```bash
# Tool Server
uvicorn src.apps.tool_server.main:app --host 0.0.0.0 --port 8000 --reload

# Qdrant (via Docker untuk local dev)
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant

# Open WebUI (via pip)
PORT=8080 uvicorn open_webui.main:app --host 0.0.0.0 --port 8080

# Health checks
curl http://localhost:8000/health          # Tool Server
curl http://localhost:6333/healthz         # Qdrant
curl http://localhost:8099/               # PDF Indexing health probe
```

| Service | Local URL |
|---|---|
| Tool Server API | `http://localhost:8000` |
| Tool Server Swagger | `http://localhost:8000/docs` |
| Tool Server OpenAPI | `http://localhost:8000/openapi.json` |
| Qdrant REST API | `http://localhost:6333` |
| Qdrant Dashboard | `http://localhost:6333/dashboard` |
| Open WebUI | `http://localhost:8080` |
| PDF Indexing Health | `http://localhost:8099` |
