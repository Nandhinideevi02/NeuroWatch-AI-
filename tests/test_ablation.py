"""
Tests for src/experiments/ablation.py — Stage 6 feature-group ablation.

Uses synthetic feature data — NOT real DementiaNet results. Verifies the
ablation framework's mechanics: it actually re-runs cross-validation per
combination, correctly restricts feature columns, correctly SKIPS
combinations that are entirely unavailable (rather than reporting a
meaningless all-imputed result), and never fabricates a number for a
combination it didn't actually run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments import ablation
from src.features import feature_fusion


def _synthetic_table(all_nan_groups=None, seed=42):
    all_nan_groups = all_nan_groups or []
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(12):
        for _ in range(rng.integers(1, 3)):
            row = {"sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1,
                   "original_condition": "dementia", "source_group": "dementia"}
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = np.nan if any(g in name for g in all_nan_groups) else rng.normal(1.0, 1.0)
            rows.append(row); sid += 1
    for p in range(14):
        for _ in range(rng.integers(1, 3)):
            row = {"sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0,
                   "original_condition": "no_dementia", "source_group": "nodementia"}
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = np.nan if any(g in name for g in all_nan_groups) else rng.normal(0.0, 1.0)
            rows.append(row); sid += 1
    return feature_fusion.build_feature_table(rows, {})


@pytest.fixture
def base_config():
    return {
        "modeling": {"cv_folds": 5, "xgboost": {"n_estimators": 20, "random_state": 42}},
        "project": {"random_seed": 42},
        "paths": {"outputs_metrics": "outputs/metrics"},
    }


def test_all_combinations_present_in_output(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.experiments.ablation.project_root", lambda: tmp_path)
    table = _synthetic_table()
    results = ablation.run_ablation_study(table, base_config)
    assert set(results["combination_name"]) == {name for name, _ in ablation.FEATURE_GROUP_COMBINATIONS}
    assert len(results) == len(ablation.FEATURE_GROUP_COMBINATIONS)


def test_fully_unavailable_group_is_skipped_not_fabricated(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.experiments.ablation.project_root", lambda: tmp_path)
    table = _synthetic_table(all_nan_groups=["semantic"])
    results = ablation.run_ablation_study(table, base_config)

    semantic_row = results[results["combination_name"] == "semantic_only"].iloc[0]
    assert semantic_row["skipped"] == True
    assert "unavailable" in semantic_row["skip_reason"]
    assert pd.isna(semantic_row.get("accuracy_mean", np.nan))

    # acoustic_only should be unaffected (not all-NaN) and produce a real result.
    acoustic_row = results[results["combination_name"] == "acoustic_only"].iloc[0]
    assert acoustic_row["skipped"] == False
    assert 0.0 <= acoustic_row["accuracy_mean"] <= 1.0


def test_results_saved_to_csv(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.experiments.ablation.project_root", lambda: tmp_path)
    table = _synthetic_table()
    ablation.run_ablation_study(table, base_config)
    out_path = tmp_path / "outputs" / "metrics" / "ablation_results.csv"
    assert out_path.is_file()
    reloaded = pd.read_csv(out_path)
    assert len(reloaded) == len(ablation.FEATURE_GROUP_COMBINATIONS)


def test_plot_ablation_comparison_handles_skipped_combinations(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.experiments.ablation.project_root", lambda: tmp_path)
    table = _synthetic_table(all_nan_groups=["semantic", "linguistic"])
    results = ablation.run_ablation_study(table, base_config)
    out_path = tmp_path / "outputs" / "figures" / "ablation.png"
    ablation.plot_ablation_comparison(results, out_path)
    assert out_path.is_file()


def test_full_feature_count_matches_all_groups_combined(base_config, tmp_path, monkeypatch):
    monkeypatch.setattr("src.experiments.ablation.project_root", lambda: tmp_path)
    table = _synthetic_table()
    results = ablation.run_ablation_study(table, base_config)
    all_features_row = results[results["combination_name"] == "all_features"].iloc[0]
    assert all_features_row["n_features"] == len(feature_fusion.ALL_FEATURE_NAMES)
