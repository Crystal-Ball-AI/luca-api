"""
LUCA prediction script (bundle-aware).

Loads a LUCA model bundle (V1 or V2) and exposes predict_transition(transition_dict)
for single-transition predictions. Input contract is driven by the loaded bundle's
ordered_feature_list, numeric_feature_list, and categorical_feature_list.
Does not modify the bundle or retrain.

Supports:
- models/luca_v1_global.joblib (default)
- models/luca_v2_league_aware.joblib (pass bundle_path)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "models" / "luca_v1_global.joblib"

# Fields that are optional when present in the bundle (missing -> 0.0 + warning)
OPTIONAL_NUMERIC_FIELDS = {"from_shots_per90", "from_nineties"}

# Lazy-loaded bundle for repeated calls (when using default path)
_bundle: dict[str, Any] | None = None


def _load_bundle(path: Path | None = None) -> dict[str, Any]:
    """Load and cache the LUCA bundle. Raises FileNotFoundError if path does not exist."""
    global _bundle
    p = path if path is not None else DEFAULT_BUNDLE_PATH
    p = Path(p).resolve()
    if not p.exists():
        raise FileNotFoundError(f"LUCA bundle not found: {p}")
    if _bundle is None or path is not None:
        loaded = joblib.load(p)
        if path is not None:
            return loaded
        _bundle = loaded
    return _bundle


def _safe_float(x: Any) -> float:
    """Convert to float; use 0.0 for None, empty, or invalid."""
    if x is None or x == "":
        return 0.0
    try:
        return float(x)
    except (ValueError, TypeError):
        return 0.0


def _validate_and_prepare_input(transition_dict: dict[str, Any], bundle: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """
    Validate transition_dict using the bundle's feature lists. Required = all columns
    in ordered_feature_list except OPTIONAL_NUMERIC_FIELDS. Build a one-row DataFrame
    in bundle order. Returns (df, warnings).
    """
    warnings: list[str] = []
    ordered = bundle["ordered_feature_list"]
    numeric_list = bundle["numeric_feature_list"]
    cat_list = bundle.get("categorical_feature_list") or []

    required_fields = [c for c in ordered if c not in OPTIONAL_NUMERIC_FIELDS]

    # Required: must be present
    missing = [k for k in required_fields if k not in transition_dict]
    if missing:
        raise ValueError(
            f"Missing required fields: {missing}. "
            f"Required for this bundle: {required_fields}."
        )

    # Categorical (from bundle): must be non-empty strings
    for k in cat_list:
        v = transition_dict.get(k)
        if v is not None and not isinstance(v, str):
            raise ValueError(f"Field '{k}' must be a string, got {type(v).__name__}.")
        if v is None or (isinstance(v, str) and v.strip() == ""):
            raise ValueError(f"Field '{k}' must be a non-empty string.")

    # Build row in bundle order
    row: dict[str, Any] = {}
    for col in ordered:
        if col in numeric_list:
            val = transition_dict.get(col)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                if col in OPTIONAL_NUMERIC_FIELDS:
                    row[col] = 0.0
                    warnings.append(f"Optional field '{col}' missing; used 0.0")
                else:
                    raise ValueError(f"Required numeric field '{col}' is missing or empty.")
            else:
                row[col] = _safe_float(val)
        else:
            raw = transition_dict.get(col)
            row[col] = str(raw).strip() if raw is not None else "unknown"

    df = pd.DataFrame([row])
    return df, warnings


def predict_transition(transition_dict: dict[str, Any], bundle_path: Path | None = None) -> dict[str, Any]:
    """
    Predict to_goals_per90 and to_assists_per90 for one transition.

    Args:
        transition_dict: One transition. Required fields depend on the bundle:
            V1: from_goals_per90, from_assists_per90, from_minutes, from_age, from_position, direction.
            V2: same minus direction; add league_strength_from, league_strength_to, league_strength_delta.
        bundle_path: Path to .joblib bundle; if None, uses default (V1).

    Returns:
        {
            "predicted_goals_per90": float,
            "predicted_assists_per90": float,
            "model_version": str,
            "warnings": list[str]
        }
        If the bundle contains model_shots, also includes "predicted_shots_per90": float.

    Raises:
        FileNotFoundError: If bundle file does not exist.
        ValueError: If required fields are missing or invalid.
    """
    bundle = _load_bundle(bundle_path)

    df, warnings = _validate_and_prepare_input(transition_dict, bundle)
    ordered = bundle["ordered_feature_list"]
    X = bundle["preprocessor"].transform(df[ordered])
    pred_goals = float(bundle["model_goals"].predict(X)[0])
    pred_assists = float(bundle["model_assists"].predict(X)[0])
    meta = bundle.get("metadata") or {}
    model_version = meta.get("model_version", "luca")

    out = {
        "predicted_goals_per90": pred_goals,
        "predicted_assists_per90": pred_assists,
        "model_version": model_version,
        "warnings": warnings,
    }
    if "model_shots" in bundle:
        pred_shots = float(bundle["model_shots"].predict(X)[0])
        out["predicted_shots_per90"] = pred_shots
    return out


if __name__ == "__main__":
    # Default: V1 bundle
    example_v1 = {
        "from_goals_per90": 0.35,
        "from_assists_per90": 0.12,
        "from_minutes": 2500,
        "from_age": 24,
        "from_position": "FW",
        "direction": "UP",
    }
    result = predict_transition(example_v1)
    print("Input (V1 example):", example_v1)
    print("Output:", result)
