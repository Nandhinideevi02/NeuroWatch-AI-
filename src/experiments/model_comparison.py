"""
XGBoost vs. LightGBM model comparison — PENDING IMPLEMENTATION (Stage 6).

Intended public interface:

    compare_models(xgb_metrics: dict, lgbm_metrics: dict, config: dict) -> pandas.DataFrame
        Builds a side-by-side comparison table (Accuracy, Precision, Recall,
        F1, ROC-AUC, Balanced Accuracy, Sensitivity, Specificity, PR-AUC,
        training time, inference time where practical — Section 9). Draws
        no conclusion about which model is "better" beyond what the actual
        numbers show.

Raises:
    NotImplementedError: always, until Stage 6.
"""

from __future__ import annotations

from typing import Any, Dict


def compare_models(xgb_metrics: Dict[str, Any], lgbm_metrics: Dict[str, Any], config: dict) -> "Any":
    """PENDING (Stage 6). See module docstring."""
    raise NotImplementedError("model_comparison.compare_models() is pending implementation.")
