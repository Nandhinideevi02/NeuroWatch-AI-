"""
Stage 5 orchestration: participant-level cross-validation training loop.

Ties together src/data/splitting.py (fold assignment), src/data/preprocessing.py
(fit-per-fold imputation/scaling), src/features/feature_fusion.py (X/feature
name extraction), and the three model-training modules
(train_xgboost/train_lightgbm/train_logistic_regression) into one
leakage-safe loop, plus SHAP-based feature importance (Stage 5's basic
per-model importance — NOT the Stage 6 cross-fold "explanation stability"
novelty in src/explainability/explanation_stability.py, which remains
pending).

Public interface:
    run_cross_validation(feature_table, config, model_names=None) -> dict

    run_cross_validation's return dict has one entry per requested model
    name, each containing: "fold_metrics" (list of per-fold dicts from
    evaluate.evaluate_model, each additionally tagged with "fold"),
    "aggregate_metrics" (from evaluate.aggregate_fold_metrics), and
    "feature_importance" (mean absolute SHAP value per feature, averaged
    across folds, if shap is available — otherwise the model's built-in
    .feature_importances_/.coef_, with which source is used recorded
    explicitly).

CRITICAL LEAKAGE DISCIPLINE (enforced here, not just documented):
    - Fold assignment (participant grouping) happens ONCE on the full
      feature_table via src.data.splitting.assign_cv_folds(), before any
      per-fold loop.
    - Inside each fold: build_preprocessing_pipeline() is fit() ONLY on
      that fold's training rows, then used to .transform() both the
      training and held-out rows. It is never fit on the held-out rows,
      and never fit on the full dataset before splitting.
    - No metadata column (sample_id/participant_id/label/
      original_condition/source_group) is ever part of X - this is
      enforced by reusing feature_fusion.get_feature_matrix() rather than
      re-deriving column exclusion here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import preprocessing, splitting
from src.features import feature_fusion
from src.models import evaluate, train_lightgbm, train_logistic_regression, train_xgboost
from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

_TRAINERS = {
    "xgboost": train_xgboost.train_xgboost,
    "lightgbm": train_lightgbm.train_lightgbm,
    "logistic_regression": train_logistic_regression.train_logistic_regression,
}


def _shap_importance(
    model_name: str,
    model: Any,
    X_val: pd.DataFrame,
    feature_names: List[str],
) -> Optional[Dict[str, float]]:
    """Compute mean absolute SHAP importance on the held-out fold.

    XGBoost SHAP computation is delegated to the centralized
    src.explainability.shap_analysis implementation so that the
    XGBoost 3.x / SHAP compatibility fix is applied consistently.

    Returns None if SHAP is unavailable or computation fails.
    """

    try:
        from src.explainability.shap_analysis import compute_shap_values

        shap_values = compute_shap_values(
            model=model,
            X=X_val,
            config={},
        )

        values = np.asarray(shap_values.values)

        # Binary classification normally gives:
        #   (n_samples, n_features)
        # Handle possible extra dimensions defensively.
        if values.ndim > 2:
            values = np.squeeze(values)

        mean_abs = np.abs(values).mean(axis=0)

        if len(mean_abs) != len(feature_names):
            raise ValueError(
                f"SHAP feature count mismatch: "
                f"{len(mean_abs)} values for {len(feature_names)} features."
            )

        return dict(
            zip(
                feature_names,
                mean_abs.astype(float).tolist(),
            )
        )

    except ImportError:
        logger.warning(
            "SHAP is not installed; skipping SHAP importance for %s.",
            model_name,
        )
        return None

    except Exception as exc:
        logger.warning(
            "SHAP importance failed for %s on this fold (%s); "
            "skipping for this fold.",
            model_name,
            exc,
        )
        return None


def _builtin_importance(model_name: str, model: Any, feature_names: List[str]) -> Optional[Dict[str, float]]:
    """Fallback feature importance using the model's own attribute, used
    only when SHAP is unavailable.
    """
    if hasattr(model, "feature_importances_"):
        return dict(zip(feature_names, np.asarray(model.feature_importances_).tolist()))
    if hasattr(model, "coef_"):
        return dict(zip(feature_names, np.abs(np.asarray(model.coef_)).ravel().tolist()))
    return None


def run_cross_validation(feature_table: pd.DataFrame, config: dict, model_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run leakage-safe, participant-grouped cross-validation for one or
    more models.

    Args:
        feature_table: output of feature_fusion.build_feature_table() —
            must contain METADATA_COLUMNS + ALL_FEATURE_NAMES.
        config: full project config.
        model_names: subset of {"xgboost", "lightgbm", "logistic_regression"}
            to train. Defaults to all three. A model whose dependency is
            unavailable (checked via train_lightgbm.is_available() for
            lightgbm) is skipped with a clear log message and reported
            under the "blocked" key of the return dict, not silently
            omitted.

    Returns:
        Dict keyed by model name -> {"fold_metrics", "aggregate_metrics",
        "feature_importance_source", "feature_importance"}, plus a
        top-level "blocked" list of (model_name, reason) for any requested
        model that could not run.
    """
    if model_names is None:
        model_names = ["xgboost", "lightgbm", "logistic_regression"]

    blocked = []
    runnable_models = []
    for name in model_names:
        if name == "lightgbm" and not train_lightgbm.is_available():
            logger.warning("lightgbm is not installed in this environment — skipping, not fabricating results.")
            blocked.append((name, "lightgbm not installed in this environment"))
            continue
        if name not in _TRAINERS:
            blocked.append((name, f"unknown model name '{name}'"))
            continue
        runnable_models.append(name)

    folded = splitting.assign_cv_folds(feature_table, config)
    n_folds = int(folded["cv_fold"].nunique())

    results: Dict[str, Any] = {"blocked": blocked, "n_folds": n_folds}

    for model_name in runnable_models:
        trainer = _TRAINERS[model_name]
        fold_metrics = []
        fold_importances = []
        importance_source = None

        for fold_idx in range(n_folds):
            train_rows = folded[folded["cv_fold"] != fold_idx]
            val_rows = folded[folded["cv_fold"] == fold_idx]

            # Participant isolation sanity check, re-verified at the point
            # of use (not just trusted from assign_cv_folds()).
            overlap = set(train_rows["participant_id"]) & set(val_rows["participant_id"])
            if overlap:
                raise AssertionError(
                    f"Leakage detected: {len(overlap)} participant(s) appear in both "
                    f"the training and validation rows of fold {fold_idx}: {overlap}"
                )

            X_train_raw, feature_names = feature_fusion.get_feature_matrix(train_rows)
            X_val_raw, _ = feature_fusion.get_feature_matrix(val_rows)
            y_train = train_rows["label"].astype(int).values
            y_val = val_rows["label"].astype(int).values

            # Fit preprocessing ONLY on this fold's training rows.
            pipeline = preprocessing.build_preprocessing_pipeline(config)
            X_train = pipeline.fit_transform(X_train_raw)
            X_val = pipeline.transform(X_val_raw)

            model = trainer(X_train, y_train, config)
            metrics = evaluate.evaluate_model(model, X_val, y_val)
            metrics["fold"] = fold_idx
            fold_metrics.append(metrics)

            X_val_df = pd.DataFrame(X_val, columns=feature_names)
            importance = _shap_importance(model_name, model, X_val_df, feature_names)
            source = "shap_mean_abs"
            if importance is None:
                importance = _builtin_importance(model_name, model, feature_names)
                source = "model_builtin" if importance is not None else None
            importance_source = importance_source or source
            if importance is not None:
                fold_importances.append(importance)

            logger.info(
                "[%s] fold %d/%d: accuracy=%.3f f1=%.3f roc_auc=%s",
                model_name, fold_idx + 1, n_folds, metrics["accuracy"], metrics["f1"], metrics["roc_auc"],
            )

        aggregate_importance = None
        if fold_importances:
            all_features = fold_importances[0].keys()
            aggregate_importance = {
                feat: float(np.mean([fi[feat] for fi in fold_importances])) for feat in all_features
            }

        results[model_name] = {
            "fold_metrics": fold_metrics,
            "aggregate_metrics": evaluate.aggregate_fold_metrics(fold_metrics),
            "feature_importance_source": importance_source,
            "feature_importance": aggregate_importance,
        }

    return results


def save_cv_results(results: Dict[str, Any], config: dict) -> Path:
    """Save the full cross-validation results dict (all models, all
    folds, aggregates, feature importances) as JSON under
    outputs/metrics/.
    """
    import json

    out_dir = project_root() / config.get("paths", {}).get("outputs_metrics", "outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage5_cv_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Saved Stage 5 cross-validation results to %s.", out_path)
    return out_path


_SAVERS = {
    "xgboost": train_xgboost.save_model,
    "lightgbm": train_lightgbm.save_model,
    "logistic_regression": train_logistic_regression.save_model,
}


def train_final_models(feature_table: pd.DataFrame, config: dict, model_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Fit one final model of each requested type on ALL available data
    (not a held-out fold) for persistence/deployment, plus a
    preprocessing pipeline fit on the same full dataset.

    This is deliberately separate from run_cross_validation(): CV exists
    to produce an unbiased performance ESTIMATE (models never see their
    own evaluation fold); this function produces the actual artifact you
    would deploy or hand to the explainability layer, trained on
    everything available since there's no held-out set to protect once
    the estimate has already been produced.

    Returns:
        Dict with "models" (model_name -> fitted model), "preprocessing_pipeline"
        (fitted sklearn Pipeline), "feature_names" (list, in column order).
    """
    if model_names is None:
        model_names = ["xgboost", "lightgbm", "logistic_regression"]

    X_raw, feature_names = feature_fusion.get_feature_matrix(feature_table)
    y = feature_table["label"].astype(int).values

    pipeline = preprocessing.build_preprocessing_pipeline(config)
    X = pipeline.fit_transform(X_raw)

    models = {}
    for name in model_names:
        if name == "lightgbm" and not train_lightgbm.is_available():
            logger.warning("lightgbm not installed — skipping final model fit for it.")
            continue
        if name not in _TRAINERS:
            continue
        models[name] = _TRAINERS[name](X, y, config)

    return {"models": models, "preprocessing_pipeline": pipeline, "feature_names": feature_names}


def save_final_models(final: Dict[str, Any], config: dict) -> Dict[str, Path]:
    """Persist the output of train_final_models(): each model via its own
    save_model(), the shared preprocessing pipeline via joblib, and the
    feature name list via feature_fusion.save_feature_schema() (single
    source of truth for column order, per that module's docstring).
    """
    import joblib

    models_dir = project_root() / config.get("paths", {}).get("models_dir", "models")
    models_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: Dict[str, Path] = {}
    for name, model in final["models"].items():
        path = models_dir / f"{name}_final.joblib"
        _SAVERS[name](model, path)
        saved_paths[name] = path

    pipeline_path = models_dir / "preprocessing_pipeline.joblib"
    joblib.dump(final["preprocessing_pipeline"], pipeline_path)
    saved_paths["preprocessing_pipeline"] = pipeline_path

    feature_fusion.save_feature_schema(final["feature_names"], config)
    saved_paths["feature_names"] = models_dir / "feature_names.json"

    logger.info("Saved %d final model artifact(s) to %s.", len(final["models"]), models_dir)
    return saved_paths
