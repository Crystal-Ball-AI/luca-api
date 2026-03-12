"""
LUCA Prediction API — FastAPI wrapper.

Default stack: hybrid model luca_v5_hybrid_goals_v3v4_assists_v1
  (scripts.predict_luca_v5_hybrid_product.predict_product_v5_hybrid).
  - Goals: V5 translation model.
  - Assists: V3/V4 league-aware bundle.
  - No `direction` required; uses from_league / to_league and league strengths.

Rollback: POST /predict_legacy uses the legacy V1-style wrapper (direction-based).
  See docs/API.md for rollback instructions.

Run from project root:
    uvicorn app.api:app --reload
"""

from __future__ import annotations

import csv as csv_module
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Default (recommended): hybrid
from scripts.predict_luca_v5_hybrid_product import predict_product_v5_hybrid

# Legacy rollback
from scripts.predict_luca import predict_transition as predict_transition_legacy

DATA_ANALYSIS = PROJECT_ROOT / "data" / "analysis"
STRENGTHS_CSV = DATA_ANALYSIS / "luca_league_strength_estimates_v4_italy.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BUNDLE_V1 = MODELS_DIR / "luca_v1_global.joblib"

app = FastAPI(
    title="LUCA Prediction API",
    version="0.2.0",
    description="League transition prediction (goals/90, assists/90). Default: hybrid V5 goals + V3/V4 assists.",
)

# CORS: allow browser-based landing page (e.g. Netlify, local dev). For production, restrict allow_origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _load_league_strengths() -> dict[str, float]:
    """Load league -> strength (V4) from data/analysis CSV. Used to fill league_strength_* when client omits them."""
    out: dict[str, float] = {}
    if not STRENGTHS_CSV.exists():
        return out
    with open(STRENGTHS_CSV, newline="", encoding="utf-8") as f:
        for row in csv_module.DictReader(f):
            league = (row.get("league") or "").strip()
            if not league:
                continue
            try:
                out[league] = float(row.get("estimated_strength_v4", 0))
            except (ValueError, TypeError):
                out[league] = 0.0
    return out


# --- Request/response schemas (hybrid = default) ---


class PredictRequest(BaseModel):
    """Single transition for POST /predict (hybrid model). from_league and to_league required; direction is NOT used."""

    from_goals_per90: float = Field(..., description="Goals per 90 in origin season")
    from_assists_per90: float = Field(..., description="Assists per 90 in origin season")
    from_minutes: float = Field(..., description="Minutes played in origin season")
    from_age: float = Field(..., description="Age in origin season")
    from_position: str = Field(..., min_length=1, description="Position (e.g. FW, MF)")
    from_league: str = Field(..., min_length=1, description="Source league name")
    to_league: str = Field(..., min_length=1, description="Destination league name")
    from_shots_per90: float | None = Field(None, description="Shots per 90 (optional)")
    from_shots_on_target_per90: float | None = Field(None, description="Shots on target per 90 (optional)")
    from_nineties: float | None = Field(None, description="Ninety-minute units (optional)")
    league_strength_from: float | None = Field(None, description="Override: source league strength (optional)")
    league_strength_to: float | None = Field(None, description="Override: destination league strength (optional)")

    def to_transition_dict(self) -> dict[str, Any]:
        d = self.model_dump()
        transition: dict[str, Any] = {k: v for k, v in d.items() if v is not None}
        from_league_s = (transition.get("from_league") or "").strip()
        to_league_s = (transition.get("to_league") or "").strip()
        strengths = _load_league_strengths()
        if transition.get("league_strength_from") is None and from_league_s:
            transition["league_strength_from"] = strengths.get(from_league_s, 0.0)
        if transition.get("league_strength_to") is None and to_league_s:
            transition["league_strength_to"] = strengths.get(to_league_s, 0.0)
        s_from = float(transition.get("league_strength_from", 0))
        s_to = float(transition.get("league_strength_to", 0))
        transition["league_strength_delta"] = s_to - s_from
        return transition


class LegacyPredictRequest(BaseModel):
    """Legacy single transition for POST /predict_legacy (V1 direction-based)."""

    from_goals_per90: float = Field(..., description="Goals per 90 in origin season")
    from_assists_per90: float = Field(..., description="Assists per 90 in origin season")
    from_minutes: float = Field(..., description="Minutes played in origin season")
    from_age: float = Field(..., description="Age in origin season")
    from_position: str = Field(..., min_length=1, description="Position (e.g. FW, MF)")
    direction: str = Field(..., min_length=1, description="Transition direction (UP, DOWN, SAME_LEVEL, UNKNOWN)")
    from_shots_per90: float | None = Field(None, description="Shots per 90 (optional)")
    from_nineties: float | None = Field(None, description="Ninety-minute units (optional)")

    def to_transition_dict(self) -> dict[str, Any]:
        d = self.model_dump()
        return {k: v for k, v in d.items() if v is not None}


# --- Endpoints ---


@app.get("/health")
def health() -> dict[str, str]:
    """Health check."""
    return {"status": "ok", "service": "luca-api"}


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    """
    Single prediction using the recommended hybrid model
    (luca_v5_hybrid_goals_v3v4_assists_v1).
    Uses from_league and to_league; no direction field required.
    """
    try:
        transition = request.to_transition_dict()
        result = predict_product_v5_hybrid(transition)
        # Add deltas vs origin
        result["delta_goals_per90"] = result["predicted_goals_per90"] - request.from_goals_per90
        result["delta_assists_per90"] = result["predicted_assists_per90"] - request.from_assists_per90
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Model bundle not available: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/batch_predict")
def batch_predict(transitions: list[PredictRequest]) -> list[dict[str, Any]]:
    """
    Batch prediction using the hybrid model.
    Accepts a JSON list of transition objects (same fields as POST /predict body).
    Per-row failures return an object with an "error" key; the rest of the batch still returns.
    """
    results: list[dict[str, Any]] = []
    for req in transitions:
        try:
            transition = req.to_transition_dict()
            pred = predict_product_v5_hybrid(transition)
            out = dict(pred)
            out["delta_goals_per90"] = pred["predicted_goals_per90"] - req.from_goals_per90
            out["delta_assists_per90"] = pred["predicted_assists_per90"] - req.from_assists_per90
            results.append(out)
        except Exception as e:
            results.append({"error": str(e), "input": req.model_dump()})
    return results


@app.post("/predict_legacy")
def predict_legacy(request: LegacyPredictRequest) -> dict[str, Any]:
    """
    Legacy single prediction (V1 bundle, direction-based).
    Use for rollback or comparison. Default API is POST /predict (hybrid).
    """
    try:
        payload = request.to_transition_dict()
        result = predict_transition_legacy(payload, bundle_path=BUNDLE_V1)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Model bundle not available: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
