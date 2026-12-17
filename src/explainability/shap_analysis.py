"""SHAP explainability utilities for NeuroWatch AI.

All explanations are model attributions only: a feature is described as
"contributing to the model's prediction", never as causing or diagnosing
cognitive decline.
"""
from __future__ import annotations

import ast
from typing import Any, Dict

import numpy as np


class SHAPComputationError(RuntimeError):
    """Raised when a real SHAP explanation cannot be computed."""


def _patch_xgboost_shap_compatibility() -> None:
    """Patch SHAP's XGBoost UBJSON decoder for XGBoost 3.x base_score.

    XGBoost 3.x can serialize base_score as a bracketed vector string such as
    ``"[5E-1]"``. Older SHAP releases expect a scalar/list representation and
    may call ``float("[5E-1]")``. Normalising only this field at the decoded
    model boundary preserves the real model and real SHAP computation.
    """
    import shap.explainers._tree as tree

    if getattr(tree, "_neurowatch_base_score_patch", False):
        return

    original_decode = tree.decode_ubjson_buffer

    def decode_with_compatibility(fd):
        obj = original_decode(fd)
        try:
            learner = obj.get("learner", {})
            params = learner.get("learner_model_param", {})
            value = params.get("base_score")
            if isinstance(value, str):
                text = value.strip()
                if text.startswith("[") and text.endswith("]"):
                    try:
                        parsed = ast.literal_eval(text)
                        if isinstance(parsed, (list, tuple)) and len(parsed) == 1:
                            params["base_score"] = float(parsed[0])
                    except (ValueError, SyntaxError, TypeError):
                        pass
        except Exception:
            # Never corrupt model decoding because compatibility normalisation
            # itself failed; SHAP will raise its original error if necessary.
            pass
        return obj

    tree.decode_ubjson_buffer = decode_with_compatibility
    tree._neurowatch_base_score_patch = True


def compute_shap_values(model: Any, X: Any, config: dict) -> Any:
    """Compute real SHAP values for a trained supported model.

    Returns a ``shap.Explanation`` with feature values and names when the
    input exposes column names. No fabricated fallback is returned.
    """
    try:
        import shap
    except ImportError as exc:
        raise SHAPComputationError("SHAP is not installed") from exc

    try:
        if hasattr(model, "get_booster"):
            _patch_xgboost_shap_compatibility()

        X_values = X
        feature_names = list(getattr(X, "columns", [])) or None
        explainer = shap.TreeExplainer(model)
        raw = explainer.shap_values(X_values)
        if isinstance(raw, list):
            raw = raw[1] if len(raw) > 1 else raw[0]
        values = np.asarray(raw)
        if values.ndim == 1:
            values = values.reshape(1, -1)

        base_values = getattr(explainer, "expected_value", None)
        if isinstance(base_values, (list, np.ndarray)):
            base_values = np.asarray(base_values).reshape(-1)[-1]
        if base_values is None:
            base_values = 0.0

        return shap.Explanation(
            values=values,
            base_values=np.repeat(float(base_values), values.shape[0]),
            data=np.asarray(X_values),
            feature_names=feature_names,
        )
    except Exception as exc:
        raise SHAPComputationError(f"SHAP computation failed: {exc}") from exc


def global_feature_importance(shap_values: Any) -> Any:
    """Return a DataFrame ranked by mean absolute SHAP magnitude."""
    import pandas as pd

    values = np.asarray(shap_values.values if hasattr(shap_values, "values") else shap_values)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    names = getattr(shap_values, "feature_names", None)
    if names is None:
        names = [f"feature_{i}" for i in range(values.shape[1])]
    importance = np.abs(values).mean(axis=0)
    return pd.DataFrame({"feature": list(names), "mean_abs_shap": importance}).sort_values(
        "mean_abs_shap", ascending=False, ignore_index=True
    )


def explain_instance(
    shap_values: Any, sample_index: int, feature_names: Any, feature_values: Any, top_k: int
) -> Dict[str, Any]:
    """Return top-k feature contributions for one sample."""
    values = np.asarray(shap_values.values if hasattr(shap_values, "values") else shap_values)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if sample_index < 0 or sample_index >= values.shape[0]:
        raise IndexError("sample_index is outside the SHAP value matrix")

    names = list(feature_names)
    vals = np.asarray(feature_values)[sample_index]
    contributions = []
    for idx, shap_value in enumerate(values[sample_index]):
        direction = "increased" if shap_value > 0 else "decreased" if shap_value < 0 else "did not change"
        contributions.append({
            "feature": names[idx],
            "value": float(vals[idx]),
            "shap_value": float(shap_value),
            "direction": direction,
            "interpretation": f"{names[idx]} contributed to the model prediction and {direction} the model output.",
        })
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return {"sample_index": sample_index, "top_features": contributions[: max(0, int(top_k))]}
