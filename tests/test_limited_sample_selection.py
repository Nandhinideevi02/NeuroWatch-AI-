"""
Regression tests for src.data.splitting.select_limited_sample() and
scripts/run_stage5_training.resolve_working_manifest().

Root cause this guards against: scripts/run_stage5_training.py originally
selected a --limit smoke-test sample via a naive `manifest.head(limit)`.
The real canonical manifest (data/processed/canonical_manifest.csv) is
ordered dementia-first (label=1 for the first 131 rows), so any --limit
smaller than that block silently produced a single-class sample, which
then made XGBoost fail with "Invalid classes inferred from unique values
of y. Expected: [0], got [1]" inside src/models/train_xgboost.py.

These tests use small SYNTHETIC manifests shaped like the real one (same
columns/semantics) — not the real 455-row dataset — so they run without
requiring real audio and cover edge cases (e.g. "too few participants for
CV folds") deliberately, not just the happy path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import splitting

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import run_stage5_training  # noqa: E402


def _synthetic_manifest(n_dementia_participants=20, n_control_participants=25, seed=0):
    """Ordered dementia-first, exactly like the real canonical manifest,
    so a regression back to `.head(limit)` would be caught.
    """
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(n_dementia_participants):
        for _ in range(rng.integers(1, 4)):
            rows.append({"sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1})
            sid += 1
    for p in range(n_control_participants):
        for _ in range(rng.integers(1, 4)):
            rows.append({"sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0})
            sid += 1
    return pd.DataFrame(rows)


@pytest.fixture
def base_config():
    return {"modeling": {"cv_folds": 5}, "project": {"random_seed": 42}}


# --------------------------------------------------------------------------
# 1. Limited smoke-test data contains both classes when possible.
# --------------------------------------------------------------------------

def test_select_limited_sample_contains_both_classes(base_config):
    manifest = _synthetic_manifest()
    sample = splitting.select_limited_sample(manifest, limit=10, config=base_config)
    assert set(sample["label"].unique()) == {0, 1}


def test_select_limited_sample_reproduces_the_original_bug_scenario():
    """The exact failure mode reported: --limit smaller than the
    dementia-only block at the head of the manifest. Confirms the fix
    actually addresses the reported scenario, not just a contrived case.
    """
    manifest = _synthetic_manifest(n_dementia_participants=50, n_control_participants=50)
    # first 40 rows would be pure-dementia under the old `.head(40)` bug,
    # since dementia participants are listed first.
    assert (manifest.iloc[:40]["label"] == 1).all()

    config = {"modeling": {"cv_folds": 5}, "project": {"random_seed": 42}}
    sample = splitting.select_limited_sample(manifest, limit=10, config=config)
    assert 0 in sample["label"].values and 1 in sample["label"].values


# --------------------------------------------------------------------------
# 2. Participant-level grouping is preserved.
# --------------------------------------------------------------------------

def test_select_limited_sample_never_splits_a_participant(base_config):
    manifest = _synthetic_manifest()
    sample = splitting.select_limited_sample(manifest, limit=15, config=base_config)
    selected_pids = set(sample["participant_id"])
    # Every recording belonging to a selected participant, anywhere in the
    # FULL manifest, must be present in the sample - none held back.
    full_rows_for_selected = manifest[manifest["participant_id"].isin(selected_pids)]
    assert len(full_rows_for_selected) == len(sample)


def test_select_limited_sample_never_duplicates_rows(base_config):
    manifest = _synthetic_manifest()
    sample = splitting.select_limited_sample(manifest, limit=20, config=base_config)
    assert sample["sample_id"].is_unique
    # every selected row's data must exactly match its row in the original manifest
    merged = sample.merge(manifest, on="sample_id", suffixes=("", "_orig"))
    assert (merged["label"] == merged["label_orig"]).all()
    assert (merged["participant_id"] == merged["participant_id_orig"]).all()


# --------------------------------------------------------------------------
# 3. No participant appears across train/test folds on the selected sample.
# --------------------------------------------------------------------------

def test_selected_sample_supports_leakage_free_cv_folds(base_config):
    manifest = _synthetic_manifest()
    sample = splitting.select_limited_sample(manifest, limit=12, config=base_config)
    folded = splitting.assign_cv_folds(sample, base_config)
    n_folds = folded["cv_fold"].nunique()
    for fold_idx in range(n_folds):
        train_pids = set(folded[folded["cv_fold"] != fold_idx]["participant_id"])
        val_pids = set(folded[folded["cv_fold"] == fold_idx]["participant_id"])
        assert not (train_pids & val_pids), f"Fold {fold_idx} leaks participants."


# --------------------------------------------------------------------------
# 4. The full dataset path is unaffected by the smoke-test limit.
# --------------------------------------------------------------------------

def test_resolve_working_manifest_returns_full_manifest_unchanged_when_no_limit(base_config):
    manifest = _synthetic_manifest()
    result = run_stage5_training.resolve_working_manifest(manifest, None, base_config)
    assert result is manifest  # identically the same object - no copy, no filtering, no reordering
    pd.testing.assert_frame_equal(result, manifest)


def test_resolve_working_manifest_delegates_to_select_limited_sample_when_limit_set(base_config, monkeypatch):
    manifest = _synthetic_manifest()
    called_with = {}

    def _fake_select(m, limit, config):
        called_with["limit"] = limit
        return m.head(limit)  # stand-in, just to prove delegation happened

    monkeypatch.setattr(run_stage5_training.splitting, "select_limited_sample", _fake_select)
    result = run_stage5_training.resolve_working_manifest(manifest, 7, base_config)
    assert called_with["limit"] == 7
    assert len(result) == 7


# --------------------------------------------------------------------------
# 5. Clear error when the requested/available sample is genuinely too
#    small to contain both classes / support the configured CV folds.
# --------------------------------------------------------------------------

def test_select_limited_sample_raises_if_only_one_class_in_full_manifest(base_config):
    manifest = _synthetic_manifest(n_control_participants=0)
    with pytest.raises(ValueError, match="only 1 distinct label"):
        splitting.select_limited_sample(manifest, limit=10, config=base_config)


def test_select_limited_sample_raises_if_a_label_has_too_few_participants_for_cv_folds():
    manifest = _synthetic_manifest(n_dementia_participants=3, n_control_participants=25)
    config = {"modeling": {"cv_folds": 5}, "project": {"random_seed": 42}}
    with pytest.raises(ValueError, match="fewer than config.modeling.cv_folds"):
        splitting.select_limited_sample(manifest, limit=10, config=config)


def test_select_limited_sample_returns_minimum_viable_sample_when_it_exceeds_limit(base_config, caplog):
    """If satisfying both-classes + cv_folds requires more rows than
    `limit`, the function must return the minimum viable sample (never
    silently truncate below it, which would reintroduce the original
    single-class bug) and must warn about it clearly.
    """
    manifest = _synthetic_manifest(n_dementia_participants=10, n_control_participants=10, seed=1)
    config = {"modeling": {"cv_folds": 5}, "project": {"random_seed": 42}}
    sample = splitting.select_limited_sample(manifest, limit=1, config=config)
    assert set(sample["label"].unique()) == {0, 1}
    assert sample.groupby("label")["participant_id"].nunique().min() >= 5
    assert len(sample) > 1  # necessarily exceeds the requested limit=1
