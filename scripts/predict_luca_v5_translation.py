from __future__ import annotations

"""
LUCA V5 translation prediction helper (goals/90 only).

Loads the LUCA V5 translation Ridge bundle and exposes predict_luca_v5_translation(transition_dict)
for single-transition predictions.

Input contract (required fields for this bundle):
- from_goals_per90
- from_assists_per90
- from_shots_per90
- from_shots_on_target_per90
- from_age
- league_strength_delta

The bundle itself is trained on:
- numeric features above
- interaction terms goals_x_delta, shots_x_delta, age_x_delta
- categorical feature from_position_group (FW/MF/DF/GK/UNK)

This helper:
- derives from_position_group from an input `from_position` string, if provided,
- derives interaction terms automatically,
- does NOT use style/aggression proxies or league-fit signals.
"""

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "models" / "luca_v5_translation_ridge.joblib"

REQUIRED_NUMERIC_FIELDS = {
    "from_goals_per90",
    "from_assists_per90",
    "from_shots_per90",
    "from_shots_on_target_per90",
    "from_age",
    "league_strength_delta",
}


_bundle_cache: Dict[Path, dict] = {}


def _load_bundle(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else DEFAULT_BUNDLE_PATH
    p = p.resolve()
    if not p.exists():
        raise FileNotFoundError(f"LUCA V5 translation bundle not found: {p}")
    if p not in _bundle_cache:
        _bundle_cache[p] = joblib.load(p)
    return _bundle_cache[p]


def _safe_float(x: Any) -> float:
    if x is None or x == "":
        return 0.0
    try:
        return float(x)
    except (ValueError, TypeError):
        return 0.0


def _map_position_group(raw_pos: str | None) -> str:
    if not raw_pos:
        return "UNK"
    p = raw_pos.upper()
    if "GK" in p:
        return "GK"
    if "FW" in p or "ST" in p:
        return "FW"
    if "MF" in p or "AM" in p or "DM" in p:
        return "MF"
    if "DF" in p or "CB" in p or "FB" in p or "WB" in p:
        return "DF"
    return raw_pos


def _build_feature_row(transition: dict[str, Any], bundle: dict[str, Any]) -> Dict[str, Any]:
    """
    Build a single feature row matching the bundle's ordered_feature_list:
    numeric + categorical + interaction features.
    """
    ordered = bundle["ordered_feature_list"]
    numeric_list = set(bundle["numeric_feature_list"])

    missing = [k for k in REQUIRED_NUMERIC_FIELDS if k not in transition]
    if missing:
        raise ValueError(f"Missing required numeric fields for V5 translation: {missing}")

    row: Dict[str, Any] = {}

    # Base numeric inputs
    from_goals = _safe_float(transition.get("from_goals_per90"))
    from_assists = _safe_float(transition.get("from_assists_per90"))
    from_shots = _safe_float(transition.get("from_shots_per90"))
    from_shots_on_target = _safe_float(transition.get("from_shots_on_target_per90"))
    from_age = _safe_float(transition.get("from_age"))
    league_delta = _safe_float(transition.get("league_strength_delta"))

    # Interaction terms
    goals_x_delta = from_goals * league_delta
    shots_x_delta = from_shots * league_delta
    age_x_delta = from_age * league_delta

    # Position group
    pos_raw = transition.get("from_position") or transition.get("from_position_group")
    from_position_group = _map_position_group(pos_raw if isinstance(pos_raw, str) else None)

    base_values = {
        "from_goals_per90": from_goals,
        "from_assists_per90": from_assists,
        "from_shots_per90": from_shots,
        "from_shots_on_target_per90": from_shots_on_target,
        "from_age": from_age,
        "league_strength_delta": league_delta,
        "goals_x_delta": goals_x_delta,
        "shots_x_delta": shots_x_delta,
        "age_x_delta": age_x_delta,
        "from_position_group": from_position_group,
    }

    for col in ordered:
        if col in base_values:
            row[col] = base_values[col]
        elif col in numeric_list:
            row[col] = 0.0
        else:
            # Any unexpected categorical feature: default to "UNK"
            row[col] = "UNK"

    return row


def predict_luca_v5_translation(
    transition: dict[str, Any],
    bundle_path: Path | None = None,
) -> dict[str, Any]:
    """
    Predict to_goals_per90 for a single transition using the LUCA V5 translation bundle.

    Args:
        transition: dict with at least:
            - from_goals_per90
            - from_assists_per90
            - from_shots_per90
            - from_shots_on_target_per90
            - from_age
            - league_strength_delta
          Optional:
            - from_position (recommended, to derive from_position_group)
        bundle_path: optional override path to a V5 translation bundle.

    Returns:
        {
            "predicted_goals_per90": float,
            "model_version": str,
        }
    """
    bundle = _load_bundle(bundle_path)
    row = _build_feature_row(transition, bundle)

    df = pd.DataFrame([row])
    ordered = bundle["ordered_feature_list"]
    model = bundle["model"]
    X = model.named_steps["preprocess"].transform(df[ordered])
    pred = float(model.named_steps["model"].predict(X)[0])

    meta = bundle.get("metadata") or {}
    version = meta.get("model_version", "luca_v5_translation")

    return {
        "predicted_goals_per90": pred,
        "model_version": version,
    }


if __name__ == "__main__":
    example = {
        "from_goals_per90": 0.35,
        "from_assists_per90": 0.12,
        "from_shots_per90": 3.0,
        "from_shots_on_target_per90": 1.2,
        "from_age": 24,
        "from_position": "FW",
        "league_strength_delta": -0.2,
    }
    try:
        result = predict_luca_v5_translation(example)
        print("Input:", example)
        print("Output:", result)
    except FileNotFoundError as e:
        print(f"Bundle not found: {e}")

