# LUCA API — Minimal Deployment

This folder is a **minimal deployable package** for the LUCA Prediction API. Use it on Render (or similar) instead of the full repo.

## Start command (Render)

From the **root of this folder** (e.g. set as root in Render or run from `luca_api_minimal/`):

```bash
uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}
```

On Render, set the **Start Command** to the above. Render sets `PORT`; the `${PORT:-8000}` uses it when present, otherwise 8000 for local runs.

## Python version

Use **Python 3.10** or **3.11**. If your platform uses a version file:

- Create `runtime.txt` in this folder with one line: `python-3.10.12` (or `3.11.x` as available).

## Environment variables

None required. The API uses relative paths from the app (project root = folder containing `app/`).

## Local smoke test

From this folder (`deploy/luca_api_minimal/`):

```bash
# 1. Create venv and install (optional but recommended)
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Start server
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

In another terminal (from anywhere):

```bash
# Health
curl -s http://127.0.0.1:8000/health

# Single prediction (hybrid)
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"from_goals_per90":0.35,"from_assists_per90":0.12,"from_minutes":2500,"from_age":24,"from_position":"FW","from_league":"Segunda","to_league":"LaLiga"}'
```

You should get `{"status":"ok","service":"luca-api"}` from `/health` and a JSON prediction from `/predict`.

## Contents of this package (upload these; do not upload `__pycache__/` or `.venv/`)

- `app/api.py` — FastAPI app and routes
- `scripts/` — prediction modules (predict_luca, predict_luca_v5_hybrid_product, predict_luca_v5_translation, predict_luca_product)
- `models/` — luca_v1_global.joblib, luca_v3_v4_league_aware_11league.joblib, luca_v5_translation_ridge.joblib
- `data/analysis/` — luca_league_strength_estimates_v4_italy.csv
- `data/processed/` — LUCA_TRANSITIONS_GLOBAL_V3.csv
- `requirements.txt` — Python dependencies
