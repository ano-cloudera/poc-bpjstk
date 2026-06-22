# ML Forecasting Model Endpoint

CAI Model Deployment for the active workforce forecasting model (SK-ML6).

---

## Files

| File | Purpose |
|---|---|
| `model.py` | Model lifecycle — loads the champion artifact once at startup, exposes `get_model()`, `get_model_version()`, `reload()` |
| `predict.py` | FastAPI application — `/predict`, `/health`, `/reload` endpoints |

---

## API Contract (BRD Section 8.4.1)

### `POST /predict`

**Request**

```json
{
  "unit_id": "OPS001",
  "start_date": "2026-07-01",
  "forecast_horizon": 30
}
```

| Field | Type | Required | Constraints |
|---|---|---|---|
| `unit_id` | string | yes | non-blank |
| `start_date` | date (YYYY-MM-DD) | yes | — |
| `forecast_horizon` | integer | yes | 1 – 90 |

**Response 200**

```json
{
  "unit_id": "OPS001",
  "start_date": "2026-07-01",
  "forecast_horizon": 30,
  "forecasts": [
    {
      "forecast_date": "2026-07-01",
      "predicted_active_workforce": 1234.5,
      "lower_bound": 1111.1,
      "upper_bound": 1358.0
    }
  ],
  "model_version": "forecast-lgbm-20260618120000",
  "request_id": "pred-a1b2c3d4e5f6"
}
```

**Error responses**

| Status | `error` key | Cause |
|---|---|---|
| 422 | `unit_not_found` | No feature data for this `unit_id` in Impala |
| 422 | (Pydantic) | Missing or invalid request fields |
| 503 | `model_not_loaded` | Artifact failed to load at startup |
| 500 | `seed_read_error` | Impala connection failure when reading seed row |
| 500 | `inference_error` | Unexpected error during walk-forward generation |

All error bodies include `"request_id"` for correlation.

---

### `GET /health`

```json
{
  "status": "ok",
  "model_version": "forecast-lgbm-20260618120000",
  "model_ready": true,
  "artifact_path": "/data/models/forecast-lgbm-20260618120000/model.pkl"
}
```

`status` is `"degraded"` when the artifact failed to load. The process stays
alive so CAI health probes do not restart it in a crash loop.

---

### `POST /reload`

Reloads the champion artifact in-place without restarting the deployment.
Call this after running `ml_evaluation_job.py` to promote a new champion.

```json
{"reloaded": true, "model_version": "forecast-lgbm-20260619090000"}
```

---

## Deployment in CAI

### Step 1 — Prerequisites

Run the full ML pipeline first:

```bash
python jobs/ml_preprocess_job.py
python jobs/ml_transform_job.py
python jobs/ml_training_job.py --model lgbm
python jobs/ml_evaluation_job.py --artifacts /data/models/<version>/model.pkl
```

After `ml_evaluation_job.py` completes, the champion pointer exists at:

```
$FILE_STORAGE_PATH/models/champion.txt
```

### Step 2 — Project environment variables

Set these in **CAI Project Settings > Environment Variables**:

| Variable | Example | Notes |
|---|---|---|
| `FILE_STORAGE_PATH` | `/data/pdf_storage` | Root of project file storage |
| `IMPALA_HOST` | `impala.cdp.example.com` | Required for seed row reads |
| `IMPALA_USER` | `svc-forecast` | |
| `IMPALA_PASSWORD` | `***` | |
| `IMPALA_AUTH_MODE` | `ldap` | `ldap` / `kerberos` / `plain` |
| `MODEL_ARTIFACT_PATH` | *(optional)* | Set to bypass champion pointer |
| `LOG_LEVEL` | `INFO` | |

### Step 3 — Create a CAI Model Deployment

1. In the CAI project, go to **Model Deployments > New Deployment**
2. Set **Script**: `src/ml/serving/predict.py`
3. Set **Function**: leave blank (FastAPI app — not a function-based deployment)
4. Set **Replicas**: 1 (PoC)
5. Set **CPU**: 2 cores, **Memory**: 4 GB (adjust for model size)
6. **Do not** request GPU — this model runs on CPU only (rules.md R8)
7. Copy the deployment URL and set it as `ML_FORECAST_ENDPOINT_URL` in the
   Tool Server project environment variables

### Step 4 — Verify

```bash
# Health check
curl https://<deployment-url>/health

# Sample prediction
curl -s -X POST https://<deployment-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"unit_id": "OPS001", "start_date": "2026-07-01", "forecast_horizon": 7}' \
  | python3 -m json.tool
```

---

## Running Locally

```bash
# From project root
uvicorn src.ml.serving.predict:app --host 0.0.0.0 --port 8080 --reload
```

Then open `http://localhost:8080/docs` for the interactive Swagger UI.

For local runs, set `MODEL_ARTIFACT_PATH` to a local `.pkl` file to skip the
champion pointer lookup:

```bash
export MODEL_ARTIFACT_PATH=/tmp/models/forecast-lgbm-20260618/model.pkl
uvicorn src.ml.serving.predict:app --host 0.0.0.0 --port 8080 --reload
```

---

## Forecast Logic

The endpoint uses a **walk-forward** strategy:

1. Reads the most recent row for `unit_id` from `ml_feature.workforce_feature_store`
   (the "seed" row — last date with known actual workforce counts).
2. Advances day-by-day from the seed date, rebuilding lag and rolling features
   at each step using the previous predictions as inputs.
3. Collects output for days falling within `[start_date, start_date + horizon - 1]`.

If `start_date` is beyond the seed date, the engine silently walks forward
through the gap before collecting output — predictions further from the seed
carry more uncertainty, which grows with the horizon.

Confidence bounds are ±10% of the point prediction (placeholder for PoC).

---

## Updating the Champion Model

To deploy a new model version without downtime:

```bash
# 1. Train a new model
python jobs/ml_training_job.py --model lgbm

# 2. Evaluate and promote it
python jobs/ml_evaluation_job.py --artifacts /data/models/<new-version>/model.pkl

# 3. Hot-reload the running deployment
curl -X POST https://<deployment-url>/reload
```

The `/reload` endpoint re-reads `champion.txt` and swaps the in-memory model.
Inflight requests complete with the old model; new requests use the new one
after the reload returns.

---

## Connecting to the Forecast Tool

The Forecast Tool (`src/tools/forecast_tool/service.py`) calls this endpoint
when no cached result is found in Impala (rules.md R14). Set:

```
ML_FORECAST_ENDPOINT_URL=https://<deployment-url>/predict
ML_FORECAST_ENDPOINT_API_KEY=<token-if-required>
```

in the Tool Server environment. The Forecast Tool sends the same
`unit_id` / `start_date` / `forecast_horizon` payload and reads the
`forecasts` array from the response.
