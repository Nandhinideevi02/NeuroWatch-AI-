"""
Tests for src/explainability/explanation_stability.py — Stage 6.

Uses synthetic feature data. Verifies the stability-analysis MECHANICS
(fold rankings are produced, metrics are computed correctly on
hand-checkable cases) — not any claim about real feature stability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.explainability import explanation_stability as es
from src.features import feature_fusion


def _synthetic_table(seed=42, n_dementia=12, n_control=14):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(n_dementia):
        for _ in range(rng.integers(1, 3)):
            row = {"sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1,
                   "original_condition": "dementia", "source_group": "dementia"}
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = rng.normal(1.0, 1.0)
            rows.append(row); sid += 1
    for p in range(n_control):
        for _ in range(rng.integers(1, 3)):
            row = {"sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0,
                   "original_condition": "no_dementia", "source_group": "nodementia"}
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = rng.normal(0.0, 1.0)
            rows.append(row); sid += 1
    return feature_fusion.build_feature_table(rows, {})


@pytest.fixture
def base_config():
    return {
        "modeling": {"cv_folds": 4, "xgboost": {"n_estimators": 20, "random_state": 42}},
        "project": {"random_seed": 42},
        "paths": {"outputs_metrics": "outputs/metrics"},
    }


def test_run_stability_analysis_produces_per_fold_rankings(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.explainability.explanation_stability.project_root", lambda: tmp_path)
    table = _synthetic_table()
    rankings = es.run_stability_analysis(table, base_config)

    assert set(rankings["fold"].unique()) == set(range(4))
    for fold in range(4):
        fold_ranks = rankings[rankings["fold"] == fold]["rank"]
        assert sorted(fold_ranks) == list(range(1, len(feature_fusion.ALL_FEATURE_NAMES) + 1))

    out_path = tmp_path / "outputs" / "metrics" / "explanation_stability_fold_rankings.csv"
    assert out_path.is_file()


def test_compute_stability_metrics_perfect_agreement():
    """Hand-built case: every fold has IDENTICAL rankings -> stability
    metrics must reflect perfect agreement (correlation ~1.0, Jaccard
    exactly 1.0), not some arbitrary number.
    """
    features = ["f1", "f2", "f3", "f4", "f5"]
    importances = [5.0, 4.0, 3.0, 2.0, 1.0]  # f1 always most important, ..., f5 least
    records = []
    for fold in range(3):
        for rank, (feat, val) in enumerate(zip(features, importances), start=1):
            records.append({"fold": fold, "feature": feat, "mean_abs_shap": val, "rank": rank})
    fold_rankings = pd.DataFrame(records)

    metrics = es.compute_stability_metrics(fold_rankings, top_k=3)
    assert metrics["mean_pairwise_spearman_correlation"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["mean_top_k_jaccard_overlap"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["most_stable_top_features"][:3] == ["f1", "f2", "f3"]
    for feat in features:
        assert metrics["per_feature_importance"][feat]["std"] == pytest.approx(0.0, abs=1e-6)


def test_compute_stability_metrics_perfect_disagreement():
    """Hand-built case: fold 0 and fold 1 have EXACTLY REVERSED rankings
    -> Spearman correlation must be close to -1.0.
    """
    features = ["f1", "f2", "f3", "f4", "f5"]
    records = []
    for rank, feat in enumerate(features, start=1):
        records.append({"fold": 0, "feature": feat, "mean_abs_shap": 6 - rank, "rank": rank})
    for rank, feat in enumerate(reversed(features), start=1):
        records.append({"fold": 1, "feature": feat, "mean_abs_shap": 6 - rank, "rank": rank})
    fold_rankings = pd.DataFrame(records)

    metrics = es.compute_stability_metrics(fold_rankings, top_k=3)
    assert metrics["mean_pairwise_spearman_correlation"] == pytest.approx(-1.0, abs=1e-6)


def test_compute_stability_metrics_empty_raises():
    with pytest.raises(ValueError):
        es.compute_stability_metrics(pd.DataFrame())


def test_plot_stability_figures_creates_files(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.explainability.explanation_stability.project_root", lambda: tmp_path)
    table = _synthetic_table()
    rankings = es.run_stability_analysis(table, base_config)
    metrics = es.compute_stability_metrics(rankings)
    out_dir = tmp_path / "outputs" / "figures"
    es.plot_stability_figures(rankings, metrics, out_dir)
    assert (out_dir / "explanation_stability_top_features.png").is_file()
    assert (out_dir / "explanation_stability_correlation_heatmap.png").is_file()
