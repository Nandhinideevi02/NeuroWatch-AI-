"""
Tests for src/data/process2_loader.py — Stage 6 external validation adapter.

Uses a synthetic PROCESS-2-shaped manifest CSV — NOT real PROCESS-2 data
(not accessible in this environment; see module docstring). These tests
verify the adapter's mechanics: schema validation, one-shot evaluation
using an already-fitted pipeline, and refusal to silently proceed on a
feature-schema mismatch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import process2_loader
from src.features import feature_fusion
from src.models import cross_validation, train_xgboost


def _write_synthetic_manifest(path, n=10):
    rows = []
    for i in range(n):
        rows.append({
            "sample_id": f"p2_{i}", "participant_id": f"p2_participant_{i}",
            "label": i % 2, "relative_path": f"audio/{i}.wav",
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_process2_manifest_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        process2_loader.load_process2_manifest(tmp_path / "nope.csv", {})


def test_load_process2_manifest_missing_column_raises(tmp_path):
    bad_path = tmp_path / "bad.csv"
    pd.DataFrame({"sample_id": ["a"], "label": [1]}).to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="missing expected column"):
        process2_loader.load_process2_manifest(bad_path, {})


def test_load_process2_manifest_valid(tmp_path):
    path = _write_synthetic_manifest(tmp_path / "manifest.csv")
    df = process2_loader.load_process2_manifest(path, {})
    assert len(df) == 10
    assert set(df["label"].unique()) <= {0, 1}


def test_validate_process2_manifest_reports_duplicates():
    df = pd.DataFrame({
        "sample_id": ["a", "a", "b"], "participant_id": ["p1", "p1", "p2"],
        "label": [1, 1, 0], "relative_path": ["x", "x", "y"],
    })
    report = process2_loader.validate_process2_manifest(df)
    assert report["duplicate_sample_ids"] == ["a"]
    assert report["n_unique_participants"] == 2


def test_validate_process2_manifest_reports_non_binary_labels():
    df = pd.DataFrame({
        "sample_id": ["a", "b"], "participant_id": ["p1", "p2"],
        "label": [1, 2], "relative_path": ["x", "y"],
    })
    report = process2_loader.validate_process2_manifest(df)
    assert report["non_binary_labels"] == [2]


def _synthetic_dementianet_table(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(15):
        row = {"sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1,
               "original_condition": "dementia", "source_group": "dementia"}
        for name in feature_fusion.ALL_FEATURE_NAMES:
            row[name] = rng.normal(1.0, 1.0)
        rows.append(row); sid += 1
    for p in range(18):
        row = {"sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0,
               "original_condition": "no_dementia", "source_group": "nodementia"}
        for name in feature_fusion.ALL_FEATURE_NAMES:
            row[name] = rng.normal(0.0, 1.0)
        rows.append(row); sid += 1
    return feature_fusion.build_feature_table(rows, {})


def test_run_external_validation_end_to_end(tmp_path, monkeypatch):
    """Train a model on synthetic 'DementiaNet-shaped' data, then
    evaluate it once on synthetic 'PROCESS-2-shaped' data via the
    external validation adapter - purely a mechanics test.
    """
    monkeypatch.setattr("src.models.cross_validation.project_root", lambda: tmp_path)
    monkeypatch.setattr("src.features.feature_fusion.project_root", lambda: tmp_path)

    config = {"modeling": {"xgboost": {"n_estimators": 20, "random_state": 42}}, "project": {"random_seed": 42}}
    train_table = _synthetic_dementianet_table()
    final = cross_validation.train_final_models(train_table, config, model_names=["xgboost"])

    rng = np.random.default_rng(1)
    process2_rows = []
    for p in range(10):
        label = p % 2
        row = {"sample_id": f"p2_{p}", "participant_id": f"process2::p{p}", "label": label,
               "original_condition": "external", "source_group": "process2"}
        loc = 1.0 if label == 1 else 0.0
        for name in feature_fusion.ALL_FEATURE_NAMES:
            row[name] = rng.normal(loc, 1.0)
        process2_rows.append(row)
    process2_table = feature_fusion.build_feature_table(process2_rows, {})

    result = process2_loader.run_external_validation(
        process2_table, final["models"]["xgboost"], final["preprocessing_pipeline"], final["feature_names"], config,
    )
    assert result["dataset_source"] == "PROCESS-2 (external validation)"
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert result["metrics"]["n_samples"] == 10


def test_run_external_validation_rejects_feature_schema_mismatch():
    fake_model = train_xgboost  # irrelevant, will fail before model is used
    bad_feature_names = ["not", "matching"]
    process2_table = _synthetic_dementianet_table()
    with pytest.raises(ValueError, match="do not match"):
        process2_loader.run_external_validation(process2_table, None, None, bad_feature_names, {})
