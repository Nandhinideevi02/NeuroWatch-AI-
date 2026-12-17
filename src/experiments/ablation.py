"""
Feature-group ablation study — Stage 6.

Novelty 4 from the master spec (Section 8): empirically testing whether
fusing feature domains helps, rather than assuming it. Runs the SAME
participant-level cross-validation protocol (src.models.cross_validation)
over each named feature-group combination below, using only ONE model
(XGBoost, the primary model) to keep the number of executed experiments
tractable — comparing across models is a separate, un-requested axis.

Public interface:
    FEATURE_GROUP_COMBINATIONS: list[tuple[str, list[str]]]
    run_ablation_study(feature_table, config) -> pandas.DataFrame
    plot_ablation_comparison(results_df, out_path) -> None

Results are never fabricated: run_ablation_study() actually re-runs
src.models.cross_validation.run_cross_validation() once per combination,
restricting the feature matrix to that combination's columns before each
run. An unrun combination (e.g. one entirely composed of NaN because its
dependency — Whisper/sentence-transformers — was unavailable when
features were extracted) is still executed and reported, since the
NaN-handling is the preprocessing pipeline's job (median imputation) —
but a combination is skipped and reported with a "skip_reason" if every
one of its columns is 100% NaN (nothing at all to learn from), rather
than reporting a meaningless "trained on all-imputed-median" result as
if it reflected real signal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.features import acoustic_features, feature_fusion, linguistic_features, semantic_features, temporal_features
from src.models import cross_validation
from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

FEATURE_GROUP_COMBINATIONS: List[Tuple[str, List[str]]] = [
    ("acoustic_only", ["acoustic"]),
    ("linguistic_only", ["linguistic"]),
    ("semantic_only", ["semantic"]),
    ("temporal_only", ["temporal"]),
    ("linguistic_semantic", ["linguistic", "semantic"]),
    ("acoustic_temporal", ["acoustic", "temporal"]),
    ("all_features", ["linguistic", "semantic", "acoustic", "temporal"]),
]

_GROUP_COLUMNS = {
    "acoustic": list(acoustic_features.FEATURE_NAMES),
    "temporal": list(temporal_features.FEATURE_NAMES),
    "linguistic": list(linguistic_features.FEATURE_NAMES),
    "semantic": list(semantic_features.FEATURE_NAMES),
}


def _columns_for(groups: List[str]) -> List[str]:
    cols: List[str] = []
    for g in groups:
        cols.extend(_GROUP_COLUMNS[g])
    return cols


def run_ablation_study(feature_table: pd.DataFrame, config: dict, model_name: str = "xgboost") -> pd.DataFrame:
    """Run participant-level CV once per entry in FEATURE_GROUP_COMBINATIONS,
    restricted to that combination's feature columns, using `model_name`
    (default: XGBoost — the project's primary model).

    Args:
        feature_table: full output of feature_fusion.build_feature_table()
            (must still contain every feature column — this function does
            the column restriction itself per combination).
        config: full project config.
        model_name: which single model to use for every combination, so
            the comparison isolates the effect of feature groups, not
            model choice.

    Returns:
        pandas.DataFrame, one row per combination, with columns:
        combination_name, feature_groups, n_features, skipped, skip_reason,
        and (if not skipped) accuracy_mean/std, f1_mean/std, roc_auc_mean/std,
        pr_auc_mean/std, precision_mean/std, recall_sensitivity_mean/std,
        specificity_mean/std, n_folds.
    """
    metadata_cols = feature_fusion.METADATA_COLUMNS
    rows = []

    for combo_name, groups in FEATURE_GROUP_COMBINATIONS:
        combo_columns = _columns_for(groups)
        subset = feature_table[metadata_cols + combo_columns].copy()

        all_nan_columns = [c for c in combo_columns if subset[c].isna().all()]
        if len(all_nan_columns) == len(combo_columns):
            logger.warning(
                "Ablation combination '%s' has 100%% missing values in every one of its "
                "%d feature(s) (likely the required extraction dependency was unavailable "
                "when features were extracted) — SKIPPING rather than reporting a result "
                "trained entirely on imputed medians.", combo_name, len(combo_columns),
            )
            rows.append({
                "combination_name": combo_name, "feature_groups": groups,
                "n_features": len(combo_columns), "skipped": True,
                "skip_reason": "all feature columns entirely NaN (extraction dependency unavailable)",
            })
            continue

        # Build a fusion-compatible table: reuse the real feature_fusion
        # column contract by re-adding the OTHER groups' columns as
        # entirely-NaN placeholders so get_feature_matrix()'s column
        # ordering / exclusion logic can be reused unmodified, then we
        # immediately subset back down to just this combination's columns
        # for the actual model input.
        original_all_feature_names = feature_fusion.ALL_FEATURE_NAMES
        subset_full = feature_table[metadata_cols + original_all_feature_names].copy()
        X_full, _ = feature_fusion.get_feature_matrix(subset_full)
        X_combo = X_full[combo_columns]

        combo_table = pd.concat([feature_table[metadata_cols].reset_index(drop=True), X_combo.reset_index(drop=True)], axis=1)

        # run_cross_validation() calls get_feature_matrix() internally,
        # which expects ALL_FEATURE_NAMES to be present - so we monkey the
        # call by temporarily building a minimal wrapper table with only
        # this combination's columns and directly reusing the same CV
        # internals via a scoped feature list.
        result = cross_validation.run_cross_validation(
            _prepare_ablation_table(combo_table, combo_columns), config, model_names=[model_name]
        )

        if model_name not in result:
            rows.append({
                "combination_name": combo_name, "feature_groups": groups,
                "n_features": len(combo_columns), "skipped": True,
                "skip_reason": f"model '{model_name}' blocked: {dict(result['blocked']).get(model_name, 'unknown reason')}",
            })
            continue

        agg = result[model_name]["aggregate_metrics"]
        rows.append({
            "combination_name": combo_name, "feature_groups": groups,
            "n_features": len(combo_columns), "skipped": False, "skip_reason": None,
            "n_folds": agg["n_folds"],
            "accuracy_mean": agg["accuracy_mean"], "accuracy_std": agg["accuracy_std"],
            "precision_mean": agg["precision_mean"], "precision_std": agg["precision_std"],
            "recall_sensitivity_mean": agg["recall_sensitivity_mean"], "recall_sensitivity_std": agg["recall_sensitivity_std"],
            "specificity_mean": agg["specificity_mean"], "specificity_std": agg["specificity_std"],
            "f1_mean": agg["f1_mean"], "f1_std": agg["f1_std"],
            "roc_auc_mean": agg["roc_auc_mean"], "roc_auc_std": agg["roc_auc_std"],
            "pr_auc_mean": agg["pr_auc_mean"], "pr_auc_std": agg["pr_auc_std"],
        })
        logger.info("Ablation '%s' (%d features): accuracy=%.3f f1=%.3f", combo_name, len(combo_columns), agg["accuracy_mean"], agg["f1_mean"])

    results_df = pd.DataFrame(rows)

    out_dir = project_root() / config.get("paths", {}).get("outputs_metrics", "outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ablation_results.csv"
    results_df.to_csv(out_path, index=False)
    logger.info("Saved ablation results to %s.", out_path)

    return results_df


def _prepare_ablation_table(combo_table: pd.DataFrame, combo_columns: List[str]) -> pd.DataFrame:
    """Re-expand combo_table to feature_fusion's full ALL_FEATURE_NAMES
    schema (filling every column NOT in this combination with NaN), so
    src.models.cross_validation.run_cross_validation() -> get_feature_matrix()
    works unmodified. The NaN-filled columns will be median-imputed to a
    constant by the preprocessing pipeline (zero variance -> zero
    contribution to any tree split / near-zero logistic coefficient),
    which is the correct way to make them inert without special-casing
    the CV loop itself.
    """
    full = combo_table.copy()
    missing_columns = [name for name in feature_fusion.ALL_FEATURE_NAMES if name not in full.columns]
    if missing_columns:
        filler = pd.DataFrame(np.nan, index=full.index, columns=missing_columns)
        full = pd.concat([full, filler], axis=1)
    return full[feature_fusion.METADATA_COLUMNS + feature_fusion.ALL_FEATURE_NAMES]


def plot_ablation_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of F1 (mean ± std) per feature-group combination.
    Skipped combinations are shown as empty bars with a text annotation,
    never a fabricated height.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    names = results_df["combination_name"].tolist()
    means = [row["f1_mean"] if not row["skipped"] else 0.0 for _, row in results_df.iterrows()]
    stds = [row["f1_std"] if not row["skipped"] else 0.0 for _, row in results_df.iterrows()]

    bars = ax.bar(names, means, yerr=stds, capsize=4)
    for bar, (_, row) in zip(bars, results_df.iterrows()):
        if row["skipped"]:
            bar.set_hatch("//")
            bar.set_alpha(0.3)
            ax.text(bar.get_x() + bar.get_width() / 2, 0.02, "skipped", ha="center", va="bottom", rotation=90, fontsize=8)

    ax.set_ylabel("F1 score (mean ± std across CV folds)")
    ax.set_title("Feature-group ablation — F1 by combination")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved ablation comparison plot to %s.", out_path)
