"""
Product-facing LUCA prediction: hybrid V5 goals + V3/V4 assists.

Model version: luca_v5_hybrid_goals_v3v4_assists_v1

- Goals: from scripts.predict_luca_v5_translation (models/luca_v5_translation_ridge.joblib).
- Assists: from scripts.predict_luca with models/luca_v3_v4_league_aware_11league.joblib.

Input contract matches the current product wrapper (predict_luca_product.py):
- Same source-side player inputs (from_goals_per90, from_assists_per90, from_minutes,
  from_age, from_position, league_strength_from, league_strength_to, league_strength_delta,
  from_league, to_league; optional from_shots_per90, from_shots_on_target_per90, from_nineties).

Feature handling:
- V5 goals head: expects from_goals_per90, from_assists_per90, from_shots_per90,
  from_shots_on_target_per90, from_age, league_strength_delta, from_position (mapped to
  from_position_group internally). Missing shots are defaulted to 0.0 and a warning is added.
- V3/V4 assists head: expects the standard V2-style feature set (no shots required).

Confidence logic reuses predict_luca_product (same training stats and thresholds).
Estimated ranges are empirical prediction bands derived from temporal holdout residuals,
not formal statistical confidence intervals.

Does NOT overwrite scripts/predict_luca_product.py. Rollback: keep using
predict_luca_product.py with luca_v3_v4_league_aware_11league.joblib as default.

Integration note (app/demo.py):
- The demo can switch to the hybrid by importing predict_product_v5_hybrid from
  this module and calling it with the same transition dict (no contract change).
- Optional fields from_shots_per90 and from_shots_on_target_per90 default to 0.0
  if missing; the demo may omit them or add them when available.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
BUNDLE_V5_GOALS = MODELS_DIR / "luca_v5_translation_ridge.joblib"
BUNDLE_V34 = MODELS_DIR / "luca_v3_v4_league_aware_11league.joblib"

MODEL_VERSION_HYBRID = "luca_v5_hybrid_goals_v3v4_assists_v1"

# Empirical 80% prediction bands from temporal holdout residuals (train ≤ 2022, test ≥ 2023).
# For each target, we use residual quantiles q_0.10 and q_0.90 so that roughly 80% of
# historical outcomes fall inside [pred + q_low, pred + q_high]. These are empirical
# prediction bands, not formal statistical confidence intervals.
EMP_Q_LOW_GOALS = -0.104  # approx 10th percentile of goals residuals (y - y_pred)
EMP_Q_HI_GOALS = 0.117   # approx 90th percentile of goals residuals
EMP_Q_LOW_ASSISTS = -0.094
EMP_Q_HI_ASSISTS = 0.103

# Optional fields for V5 goals (missing -> 0.0 + warning)
V5_OPTIONAL_FOR_GOALS = {"from_shots_per90", "from_shots_on_target_per90"}


def _build_v5_goals_input(transition_dict: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    Build input dict for V5 goals predictor from product transition_dict.
    Ensures from_shots_per90 and from_shots_on_target_per90 exist (default 0.0).
    Ensures league_strength_delta exists; derives from from/to if needed.
    Returns (dict for V5, list of warnings).
    """
    warnings: list[str] = []
    v5 = dict(transition_dict)

    # Delta: use if present, else derive from league_strength_from / league_strength_to
    delta = v5.get("league_strength_delta")
    if delta is None or (isinstance(delta, str) and (delta or "").strip() == ""):
        try:
            s_from = float(v5.get("league_strength_from") or 0)
            s_to = float(v5.get("league_strength_to") or 0)
            v5["league_strength_delta"] = s_to - s_from
        except (ValueError, TypeError):
            v5["league_strength_delta"] = 0.0
    else:
        try:
            v5["league_strength_delta"] = float(delta)
        except (ValueError, TypeError):
            v5["league_strength_delta"] = 0.0

    # Shots: default 0.0 if missing so V5 predictor does not raise
    for key in V5_OPTIONAL_FOR_GOALS:
        if key not in v5 or v5[key] is None or (isinstance(v5[key], str) and (v5[key] or "").strip() == ""):
            v5[key] = 0.0
            warnings.append(f"Optional field '{key}' missing; used 0.0 for goals prediction.")

    return v5, warnings


def predict_product_v5_hybrid(
    transition_dict: dict[str, Any],
    bundle_v5_path: Path | None = None,
    bundle_v34_path: Path | None = None,
) -> dict[str, Any]:
    """
    Product-facing prediction using hybrid: V5 goals head + V3/V4 assists head.

    Returns dict with:
      predicted_goals_per90 (from V5),
      predicted_assists_per90 (from V3/V4),
      model_version,
      warnings,
      confidence_label,
      confidence_reason,
      estimated_goals_range_low/high,
      estimated_assists_range_low/high,
      source_league, destination_league, league_difficulty_context,
      league_pair_context, weak_evidence_warning.
    """
    from scripts.predict_luca import predict_transition
    from scripts.predict_luca_v5_translation import predict_luca_v5_translation
    from scripts.predict_luca_product import (
        RANGE_FIELDS,
        OPTIONAL_FIELDS,
        _compute_confidence,
        _get_training_stats,
    )

    bundle_v5 = bundle_v5_path or BUNDLE_V5_GOALS
    bundle_v34 = bundle_v34_path or BUNDLE_V34
    if not bundle_v5.exists():
        raise FileNotFoundError(f"V5 goals bundle not found: {bundle_v5}")
    if not bundle_v34.exists():
        raise FileNotFoundError(f"V3/V4 bundle not found: {bundle_v34}")

    warnings: list[str] = []

    # --- Goals from V5 ---
    v5_input, v5_warnings = _build_v5_goals_input(transition_dict)
    warnings.extend(v5_warnings)
    try:
        goals_out = predict_luca_v5_translation(v5_input, bundle_path=bundle_v5)
        pred_goals = goals_out["predicted_goals_per90"]
    except ValueError as e:
        raise ValueError(f"V5 goals prediction failed: {e}") from e

    # --- Assists from V3/V4 (same contract as current product) ---
    assists_out = predict_transition(transition_dict, bundle_path=bundle_v34)
    pred_assists = assists_out["predicted_assists_per90"]
    if assists_out.get("warnings"):
        warnings.extend(assists_out["warnings"])

    # --- Confidence (reuse product logic) ---
    optional_missing = [
        f for f in OPTIONAL_FIELDS
        if transition_dict.get(f) is None
        or (isinstance(transition_dict.get(f), str) and (transition_dict.get(f) or "").strip() == "")
    ]
    _, _, percentiles = _get_training_stats()
    out_of_range = []
    for f in RANGE_FIELDS:
        p1, p99 = percentiles.get(f, (0.0, 1.0))
        val = transition_dict.get(f)
        if val is None or val == "":
            continue
        try:
            v = float(val)
            if v < p1 or v > p99:
                out_of_range.append(f)
        except (ValueError, TypeError):
            pass

    from_league = (transition_dict.get("from_league") or "").strip()
    to_league = (transition_dict.get("to_league") or "").strip()
    from_position = transition_dict.get("from_position") or ""
    confidence_label, confidence_reason = _compute_confidence(
        from_league, to_league, from_position, optional_missing, out_of_range
    )

    if optional_missing and not any("Optional field" in w for w in warnings):
        warnings.append(f"Optional field(s) missing: {', '.join(optional_missing)}; used 0.0 for reliability.")
    if out_of_range:
        warnings.append(f"Input(s) outside typical training range: {', '.join(out_of_range)}.")

    # --- League context (same as product) ---
    league_pair_counts, similar_counts, _ = _get_training_stats()
    pair_count = league_pair_counts.get((from_league, to_league), 0) if from_league and to_league else 0
    pg = _position_group(from_position)
    similar_count = similar_counts.get((from_league, to_league, pg), 0) if from_league and to_league else 0
    if from_league and to_league:
        league_pair_context = f"{pair_count} training examples for this league pair; {similar_count} for this position group."
    else:
        league_pair_context = "League names not provided; confidence is based on inputs only."

    delta_val = transition_dict.get("league_strength_delta")
    try:
        d = float(delta_val) if delta_val not in (None, "") else None
    except (ValueError, TypeError):
        d = None
    if d is not None:
        if d > 0.05:
            league_difficulty_context = "Moving to a stronger league."
        elif d < -0.05:
            league_difficulty_context = "Moving to a softer league."
        else:
            league_difficulty_context = "Similar league strength."
    else:
        league_difficulty_context = "League difficulty not specified."

    weak_evidence_warning = ""
    if confidence_label == "low":
        weak_evidence_warning = "Limited training evidence for this league pair; use predictions with caution."

    # Estimated range: empirical 80% prediction band based on temporal residual quantiles
    goals_lo = max(0.0, pred_goals + EMP_Q_LOW_GOALS)
    goals_hi = max(0.0, pred_goals + EMP_Q_HI_GOALS)
    assists_lo = max(0.0, pred_assists + EMP_Q_LOW_ASSISTS)
    assists_hi = max(0.0, pred_assists + EMP_Q_HI_ASSISTS)

    return {
        "predicted_goals_per90": pred_goals,
        "predicted_assists_per90": pred_assists,
        "estimated_goals_range_low": goals_lo,
        "estimated_goals_range_high": goals_hi,
        "estimated_assists_range_low": assists_lo,
        "estimated_assists_range_high": assists_hi,
        "confidence_label": confidence_label,
        "confidence_reason": confidence_reason,
        "model_version": MODEL_VERSION_HYBRID,
        "warnings": warnings,
        "source_league": from_league or "(not provided)",
        "destination_league": to_league or "(not provided)",
        "league_difficulty_context": league_difficulty_context,
        "league_pair_context": league_pair_context,
        "weak_evidence_warning": weak_evidence_warning,
    }


def _position_group(pos: str) -> str:
    """Map from_position to ATTACK, WING, MIDFIELD, DEFENSE (match predict_luca_product)."""
    if not pos or not isinstance(pos, str):
        return "MIDFIELD"
    s = pos.upper().strip()
    parts = [p.strip() for p in re.split(r"[,/;]", s) if p.strip()]
    for p in parts:
        if p in ("FW", "ST", "CF", "ATTACK"):
            return "ATTACK"
        if p in ("LW", "RW", "WF", "WING"):
            return "WING"
        if p in ("MF", "CM", "DM", "AM", "LM", "RM", "MIDFIELD"):
            return "MIDFIELD"
        if p in ("DF", "CB", "FB", "LB", "RB", "WB", "DEFENSE"):
            return "DEFENSE"
    if "FW" in s or "ST" in s or "CF" in s:
        return "ATTACK"
    if "W" in s and ("LW" in s or "RW" in s or "WF" in s):
        return "WING"
    if "DF" in s or "CB" in s or "FB" in s or "WB" in s:
        return "DEFENSE"
    return "MIDFIELD"


if __name__ == "__main__":
    example = {
        "from_goals_per90": 0.35,
        "from_assists_per90": 0.12,
        "from_minutes": 2500,
        "from_age": 24,
        "from_position": "FW",
        "league_strength_from": 0.75,
        "league_strength_to": 1.0,
        "league_strength_delta": 0.25,
        "from_league": "Segunda",
        "to_league": "LaLiga",
        "from_shots_per90": 2.1,
        "from_shots_on_target_per90": 1.0,
        "from_nineties": 27.8,
    }
    print("Input (example):", example)
    result = predict_product_v5_hybrid(example)
    print("Output model_version:", result["model_version"])
    print("predicted_goals_per90:", result["predicted_goals_per90"])
    print("predicted_assists_per90:", result["predicted_assists_per90"])
    print("confidence_label:", result["confidence_label"])
    print("warnings:", result["warnings"])
