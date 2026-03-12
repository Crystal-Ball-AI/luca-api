"""
Product-facing LUCA prediction with reliability/confidence layer.

Uses the current operational default bundle (V3/V4: luca_v3_v4_league_aware_11league.joblib).
Calls predict_luca.predict_transition(), then attaches confidence_label and
confidence_reason from: league-pair coverage, similar transitions, optional
inputs missing, and input vs training range.

Does NOT retrain or modify the bundle. Keeps predict_transition() unchanged.
Rollback: pass bundle_path=BUNDLE_PATH_V2_ROLLBACK to use prior default.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from collections import Counter
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
# Operational default: V3 transitions + V4 league strengths (11 leagues, Italy)
TRANSITIONS_PATH = DATA_PROCESSED / "LUCA_TRANSITIONS_GLOBAL_V3.csv"
BUNDLE_PATH = MODELS_DIR / "luca_v3_v4_league_aware_11league.joblib"
# Rollback: prior default (7-league V2); artifact retained, do not delete
BUNDLE_PATH_V2_ROLLBACK = MODELS_DIR / "luca_v2_league_aware_7league.joblib"

TRAIN_YEAR_CUTOFF = 2022
# Confidence thresholds (from LUCA_RELIABILITY_AND_BATCH_PLAN.md)
MIN_LEAGUE_PAIR_HIGH = 30
MIN_LEAGUE_PAIR_MEDIUM = 10
MIN_SIMILAR_HIGH = 10
MIN_SIMILAR_MEDIUM = 3
PERCENTILE_LOW = 1.0   # 1st percentile
PERCENTILE_HIGH = 99.0  # 99th percentile

OPTIONAL_FIELDS = {"from_shots_per90", "from_nineties"}
RANGE_FIELDS = ["from_goals_per90", "from_assists_per90", "from_minutes", "from_age"]

# Typical MAE from matched OOS benchmark (V3+V4 on shared test). Used for a simple
# "estimated range" band: range = point ± TYPICAL_MAE (clamped to 0 for lower bound).
# This is a practical product uncertainty layer, not a formal confidence interval.
TYPICAL_MAE_GOALS = 0.09
TYPICAL_MAE_ASSISTS = 0.06


def _season_start_year(season_from: str) -> int | None:
    s = str(season_from or "").strip()
    m = re.match(r"^(\d{4})", s)
    return int(m.group(1)) if m else None


def _float(x: Any) -> float:
    if x is None or x == "":
        return np.nan
    try:
        return float(x)
    except (ValueError, TypeError):
        return np.nan


def position_to_group(pos: str) -> str:
    """Map from_position to ATTACK, WING, MIDFIELD, DEFENSE."""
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


def _load_training_stats() -> tuple[dict[tuple[str, str], int], dict[tuple[str, str, str], int], dict[str, tuple[float, float]]]:
    """
    Load LUCA_TRANSITIONS_GLOBAL_V3.csv, filter to train (season_from <= 2022).
    Returns (league_pair_counts, similar_counts, percentiles).
    - league_pair_counts: (from_league, to_league) -> count
    - similar_counts: (from_league, to_league, position_group) -> count
    - percentiles: field -> (p1, p99) for RANGE_FIELDS
    """
    league_pair_counts: Counter = Counter()
    similar_counts: Counter = Counter()
    values: dict[str, list[float]] = {f: [] for f in RANGE_FIELDS}

    if not TRANSITIONS_PATH.exists():
        return dict(league_pair_counts), dict(similar_counts), {f: (0.0, 1.0) for f in RANGE_FIELDS}

    with open(TRANSITIONS_PATH, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        year = _season_start_year(r.get("season_from") or "")
        if year is None or year > TRAIN_YEAR_CUTOFF:
            continue
        from_league = (r.get("from_league") or "").strip()
        to_league = (r.get("to_league") or "").strip()
        if not from_league or not to_league:
            continue
        pos = (r.get("from_position") or "").strip()
        pg = position_to_group(pos)
        league_pair_counts[(from_league, to_league)] += 1
        similar_counts[(from_league, to_league, pg)] += 1
        for f in RANGE_FIELDS:
            v = _float(r.get(f))
            if not np.isnan(v):
                values[f].append(v)

    percentiles = {}
    for f in RANGE_FIELDS:
        arr = values[f]
        if len(arr) < 2:
            percentiles[f] = (0.0, 1.0)
        else:
            p1 = float(np.percentile(arr, PERCENTILE_LOW))
            p99 = float(np.percentile(arr, PERCENTILE_HIGH))
            percentiles[f] = (p1, p99)

    return dict(league_pair_counts), dict(similar_counts), percentiles


# Lazy-loaded stats (training counts and percentiles)
_training_league_pair_counts: dict[tuple[str, str], int] | None = None
_training_similar_counts: dict[tuple[str, str, str], int] | None = None
_training_percentiles: dict[str, tuple[float, float]] | None = None


def _get_training_stats() -> tuple[dict[tuple[str, str], int], dict[tuple[str, str, str], int], dict[str, tuple[float, float]]]:
    global _training_league_pair_counts, _training_similar_counts, _training_percentiles
    if _training_league_pair_counts is None:
        _training_league_pair_counts, _training_similar_counts, _training_percentiles = _load_training_stats()
    return _training_league_pair_counts, _training_similar_counts, _training_percentiles


def _compute_confidence(
    from_league: str,
    to_league: str,
    from_position: str,
    optional_missing: list[str],
    out_of_range: list[str],
) -> tuple[str, str]:
    """
    Return (confidence_label, confidence_reason).
    """
    league_pair_counts, similar_counts, percentiles = _get_training_stats()
    from_league = (from_league or "").strip()
    to_league = (to_league or "").strip()
    league_pair = (from_league, to_league)
    pg = position_to_group(from_position or "")
    pair_count = league_pair_counts.get(league_pair, 0)
    similar_count = similar_counts.get((from_league, to_league, pg), 0)

    reasons = []
    if not from_league or not to_league:
        return "low", "League pair (from_league, to_league) not provided; cannot assess training coverage."
    if pair_count == 0:
        return "low", "No training examples for this league pair."
    reasons.append(f"League pair has {pair_count} training examples; position group has {similar_count}.")

    if out_of_range:
        reasons.append("Input(s) outside typical training range: " + ", ".join(out_of_range) + ".")
    if optional_missing:
        reasons.append("Optional input(s) missing: " + ", ".join(optional_missing) + " (used 0).")

    # Label logic
    if out_of_range:
        label = "low"
    elif pair_count < MIN_LEAGUE_PAIR_MEDIUM or similar_count < MIN_SIMILAR_MEDIUM:
        label = "low"
    elif pair_count >= MIN_LEAGUE_PAIR_HIGH and similar_count >= MIN_SIMILAR_HIGH and not optional_missing and not out_of_range:
        label = "high"
    elif pair_count >= MIN_LEAGUE_PAIR_MEDIUM and similar_count >= MIN_SIMILAR_MEDIUM:
        label = "medium"
    else:
        label = "medium"

    if optional_missing and label == "high":
        label = "medium"
    reason = " ".join(reasons)
    return label, reason


def predict_product(transition_dict: dict[str, Any], bundle_path: Path | None = None) -> dict[str, Any]:
    """
    Product-facing prediction: V2 output plus confidence_label and confidence_reason.

    Uses BUNDLE_PATH (luca_v3_v4_league_aware_11league.joblib) by default.
    Optional keys in transition_dict for confidence: from_league, to_league.
    If missing, confidence will be low (unknown league pair).

    Returns dict with:
      predicted_goals_per90, predicted_assists_per90,
      confidence_label ("high"|"medium"|"low"),
      confidence_reason (str),
      model_version, warnings.
    If bundle has model_shots, also predicted_shots_per90.
    """
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.predict_luca import predict_transition

    bundle_path = bundle_path or BUNDLE_PATH
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    # Base prediction (unchanged behavior)
    out = predict_transition(transition_dict, bundle_path=bundle_path)
    warnings = list(out.get("warnings") or [])

    # Optional inputs missing
    optional_missing = [f for f in OPTIONAL_FIELDS if transition_dict.get(f) is None or (isinstance(transition_dict.get(f), str) and (transition_dict.get(f) or "").strip() == "")]

    # Out-of-range check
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

    from_league = transition_dict.get("from_league") or ""
    to_league = transition_dict.get("to_league") or ""
    from_position = transition_dict.get("from_position") or ""

    confidence_label, confidence_reason = _compute_confidence(
        from_league, to_league, from_position, optional_missing, out_of_range
    )

    if optional_missing and "Optional field" not in str(warnings):
        warnings.append(f"Optional field(s) missing: {', '.join(optional_missing)}; used 0.0 for reliability.")
    if out_of_range:
        warnings.append(f"Input(s) outside typical training range: {', '.join(out_of_range)}.")

    # League and difficulty context (echo + derived)
    league_pair_counts, similar_counts, _ = _get_training_stats()
    from_league_s = (from_league or "").strip()
    to_league_s = (to_league or "").strip()
    pair_count = league_pair_counts.get((from_league_s, to_league_s), 0) if from_league_s and to_league_s else 0
    pg = position_to_group(from_position)
    similar_count = similar_counts.get((from_league_s, to_league_s, pg), 0) if from_league_s and to_league_s else 0
    if from_league_s and to_league_s:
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

    # Estimated range: point ± typical MAE (from matched OOS benchmark). Practical product layer, not a formal CI.
    pred_g = out["predicted_goals_per90"]
    pred_a = out["predicted_assists_per90"]
    goals_lo = max(0.0, pred_g - TYPICAL_MAE_GOALS)
    goals_hi = pred_g + TYPICAL_MAE_GOALS
    assists_lo = max(0.0, pred_a - TYPICAL_MAE_ASSISTS)
    assists_hi = pred_a + TYPICAL_MAE_ASSISTS

    result = {
        "predicted_goals_per90": pred_g,
        "predicted_assists_per90": pred_a,
        "estimated_goals_range_low": goals_lo,
        "estimated_goals_range_high": goals_hi,
        "estimated_assists_range_low": assists_lo,
        "estimated_assists_range_high": assists_hi,
        "confidence_label": confidence_label,
        "confidence_reason": confidence_reason,
        "model_version": out["model_version"],
        "warnings": warnings,
        "source_league": from_league_s or "(not provided)",
        "destination_league": to_league_s or "(not provided)",
        "league_difficulty_context": league_difficulty_context,
        "league_pair_context": league_pair_context,
        "weak_evidence_warning": weak_evidence_warning,
        # Internal only; do not expose raw numeric league strengths in product UI
        "league_strength_from": transition_dict.get("league_strength_from"),
        "league_strength_to": transition_dict.get("league_strength_to"),
        "league_strength_delta": transition_dict.get("league_strength_delta"),
    }
    if "predicted_shots_per90" in out:
        result["predicted_shots_per90"] = out["predicted_shots_per90"]
    return result


if __name__ == "__main__":
    # Example: one transition with league names for confidence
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
        "from_nineties": 27.8,
    }
    print("Input (example transition):", example)
    print()
    result = predict_product(example)
    print("Product output:")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print()
    print("confidence_label:", result["confidence_label"])
    print("confidence_reason:", result["confidence_reason"])
