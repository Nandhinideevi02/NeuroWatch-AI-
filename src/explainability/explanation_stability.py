"""
SHAP explanation-stability analysis — Stage 6.

Novelty 3 from the master spec: quantifying whether feature-attribution
patterns are CONSISTENT across cross-validation folds — a check on
whether the model's explanations are trustworthy/replicable, not a claim
that consistent attributions establish clinical validity.

Public interface:
    run_stability_analysis(feature_table, config, model_name="xgboost") -> pandas.DataFrame
        Columns: fold, feature, mean_abs_shap, rank (1 = most important
        in that fold).
    compute_stability_metrics(fold_rankings) -> dict
        Mean pairwise Spearman rank correlation across folds, top-10
        feature overlap (Jaccard) across folds, per-feature mean/std/CV
        of importance across folds, and an overall stability score (the
        mean pairwise Spearman correlation - simple, transparent, and
        explicitly NOT a validated clinical stability threshold).
    plot_stability_figures(fold_rankings, stability_metrics, out_dir) -> None

Requires shap to be installed (raises ImportError immediately if not,
rather than silently returning empty/fabricated results).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data import preprocessing, splitting
from src.features import feature_fusion
from src.models import train_lightgbm, train_logistic_regression, train_xgboost
from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

_TRAINERS = {
    "xgboost": train_xgboost.train_xgboost,
    "lightgbm": train_lightgbm.train_lightgbm,
    "logistic_regression": train_logistic_regression.train_logistic_regression,
}


def run_stability_analysis(feature_table: pd.DataFrame, config: dict, model_name: str = "xgboost") -> pd.DataFrame:
    """Train `model_name` on each participant-level CV fold and record
    SHAP-based feature rankings per fold, for later stability analysis.

    Raises:
        ImportError: if shap is not installed — stability analysis is
            meaningless without real SHAP values, so this is not silently
            skipped or backfilled with model.feature_importances_.
    """
    import shap

    folded = splitting.assign_cv_folds(feature_table, config)
    n_folds = int(folded["cv_fold"].nunique())
    trainer = _TRAINERS[model_name]

    records = []
    for fold_idx in range(n_folds):
        train_rows = folded[folded["cv_fold"] != fold_idx]
        val_rows = folded[folded["cv_fold"] == fold_idx]

        X_train_raw, feature_names = feature_fusion.get_feature_matrix(train_rows)
        X_val_raw, _ = feature_fusion.get_feature_matrix(val_rows)
        y_train = train_rows["label"].astype(int).values

        pipeline = preprocessing.build_preprocessing_pipeline(config)
        X_train = pipeline.fit_transform(X_train_raw)
        X_val = pipeline.transform(X_val_raw)

        model = trainer(X_train, y_train, config)

        if model_name in ("xgboost", "lightgbm"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_val)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            X_val_df = pd.DataFrame(X_val, columns=feature_names)
            explainer = shap.LinearExplainer(model, X_val_df)
            shap_values = explainer.shap_values(X_val_df)

        mean_abs_shap = np.abs(np.asarray(shap_values)).mean(axis=0)
        ranking = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False)
        for rank, (feature, value) in enumerate(ranking.items(), start=1):
            records.append({"fold": fold_idx, "feature": feature, "mean_abs_shap": float(value), "rank": rank})

        logger.info("Stability analysis fold %d/%d complete for %s.", fold_idx + 1, n_folds, model_name)

    fold_rankings = pd.DataFrame(records)

    out_dir = project_root() / config.get("paths", {}).get("outputs_metrics", "outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_rankings.to_csv(out_dir / "explanation_stability_fold_rankings.csv", index=False)

    return fold_rankings


def compute_stability_metrics(fold_rankings: pd.DataFrame, top_k: int = 10) -> Dict[str, Any]:
    """Compute cross-fold explanation-stability metrics from
    run_stability_analysis()'s output.

    Returns a dict with:
        n_folds, top_k,
        mean_pairwise_spearman_correlation (the "overall stability score"),
        mean_top_k_jaccard_overlap,
        per_feature_importance (dict: feature -> {mean, std, cv}),
        most_stable_top_features (list of the top_k features by mean
        importance, for reporting).
    """
    if fold_rankings.empty:
        raise ValueError("compute_stability_metrics() received empty fold_rankings.")

    folds = sorted(fold_rankings["fold"].unique())
    pivot = fold_rankings.pivot(index="feature", columns="fold", values="mean_abs_shap").fillna(0.0)

    from scipy.stats import spearmanr

    correlations = []
    for f1, f2 in combinations(folds, 2):
        rho, _ = spearmanr(pivot[f1], pivot[f2])
        if not np.isnan(rho):
            correlations.append(rho)
    mean_spearman = float(np.mean(correlations)) if correlations else None

    top_k_sets = []
    for f in folds:
        top_features = set(fold_rankings[(fold_rankings["fold"] == f) & (fold_rankings["rank"] <= top_k)]["feature"])
        top_k_sets.append(top_features)
    jaccards = []
    for s1, s2 in combinations(top_k_sets, 2):
        union = s1 | s2
        jaccard = len(s1 & s2) / len(union) if union else 0.0
        jaccards.append(jaccard)
    mean_jaccard = float(np.mean(jaccards)) if jaccards else None

    per_feature = {}
    for feature in pivot.index:
        values = pivot.loc[feature].values
        mean_val = float(np.mean(values))
        std_val = float(np.std(values))
        cv = float(std_val / mean_val) if mean_val > 0 else None
        per_feature[feature] = {"mean": mean_val, "std": std_val, "cv": cv}

    overall_ranking = pd.Series({f: v["mean"] for f, v in per_feature.items()}).sort_values(ascending=False)
    most_stable_top_features = list(overall_ranking.head(top_k).index)

    return {
        "n_folds": len(folds),
        "top_k": top_k,
        "mean_pairwise_spearman_correlation": mean_spearman,
        "mean_top_k_jaccard_overlap": mean_jaccard,
        "per_feature_importance": per_feature,
        "most_stable_top_features": most_stable_top_features,
    }


def plot_stability_figures(fold_rankings: pd.DataFrame, stability_metrics: Dict[str, Any], out_dir: Path) -> None:
    """Save two figures: (1) mean±std importance for the top-K most
    stable features, (2) a fold x fold Spearman correlation heatmap.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    top_features = stability_metrics["most_stable_top_features"]
    means = [stability_metrics["per_feature_importance"][f]["mean"] for f in top_features]
    stds = [stability_metrics["per_feature_importance"][f]["std"] for f in top_features]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top_features[::-1], means[::-1], xerr=stds[::-1], capsize=3)
    ax.set_xlabel("Mean |SHAP value| across folds")
    ax.set_title(f"Top {len(top_features)} most stable features (mean ± std across folds)")
    fig.tight_layout()
    fig.savefig(out_dir / "explanation_stability_top_features.png", dpi=120)
    plt.close(fig)

    folds = sorted(fold_rankings["fold"].unique())
    pivot = fold_rankings.pivot(index="feature", columns="fold", values="mean_abs_shap").fillna(0.0)
    from scipy.stats import spearmanr

    corr_matrix = np.eye(len(folds))
    for i, f1 in enumerate(folds):
        for j, f2 in enumerate(folds):
            if i != j:
                rho, _ = spearmanr(pivot[f1], pivot[f2])
                corr_matrix[i, j] = rho if not np.isnan(rho) else 0.0

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    im = ax2.imshow(corr_matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax2.set_xticks(range(len(folds)))
    ax2.set_yticks(range(len(folds)))
    ax2.set_xticklabels([f"Fold {f}" for f in folds])
    ax2.set_yticklabels([f"Fold {f}" for f in folds])
    ax2.set_title("Cross-fold SHAP ranking correlation (Spearman)")
    fig2.colorbar(im)
    fig2.tight_layout()
    fig2.savefig(out_dir / "explanation_stability_correlation_heatmap.png", dpi=120)
    plt.close(fig2)

    logger.info("Saved explanation-stability figures to %s.", out_dir)
