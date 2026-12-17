"""
Regression tests for src.utils.feature_cache — Stage 5 cache-provenance
validation.

Root cause this guards against: scripts/run_stage5_training.py originally
reused any feature-cache CSV purely because the file existed
(`cache_path.is_file()`), with no check that it corresponded to the
CURRENT manifest selection. A real user's --limit 10 cache, created from
the pre-fix all-dementia head(10) selection, was silently reused after
the balanced-sampling fix changed what "--limit 10" means, reproducing
the exact single-class XGBoost failure the sampling fix had already
solved once.

Uses small synthetic manifests/feature tables — not the real 455-row
dataset.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data import splitting
from src.utils import feature_cache


def _synthetic_manifest(n_dementia=8, n_control=8, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(n_dementia):
        for _ in range(rng.integers(1, 3)):
            rows.append({"sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1})
            sid += 1
    for p in range(n_control):
        for _ in range(rng.integers(1, 3)):
            rows.append({"sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0})
            sid += 1
    return pd.DataFrame(rows)


def _fake_features_for(manifest):
    out = manifest[["sample_id", "participant_id", "label"]].copy()
    out["dummy_feature"] = 1.0
    return out


@pytest.fixture
def base_config():
    return {"modeling": {"cv_folds": 3}, "project": {"random_seed": 42}}


# --------------------------------------------------------------------------
# Fingerprint mechanics
# --------------------------------------------------------------------------

def test_fingerprint_is_deterministic_and_order_independent():
    manifest = _synthetic_manifest()
    fp1 = feature_cache.compute_manifest_fingerprint(manifest)
    fp2 = feature_cache.compute_manifest_fingerprint(manifest.sample(frac=1, random_state=1))  # shuffled rows
    assert fp1 == fp2


def test_fingerprint_changes_when_sample_ids_differ():
    manifest = _synthetic_manifest()
    fp_full = feature_cache.compute_manifest_fingerprint(manifest)
    fp_subset = feature_cache.compute_manifest_fingerprint(manifest.iloc[:5])
    assert fp_full != fp_subset


def test_fingerprint_changes_when_a_label_changes():
    manifest = _synthetic_manifest()
    altered = manifest.copy()
    altered.loc[altered.index[0], "label"] = 1 - altered.loc[altered.index[0], "label"]
    assert feature_cache.compute_manifest_fingerprint(manifest) != feature_cache.compute_manifest_fingerprint(altered)


def test_fingerprint_requires_needed_columns():
    with pytest.raises(ValueError, match="requires columns"):
        feature_cache.compute_manifest_fingerprint(pd.DataFrame({"sample_id": ["a"]}))


# --------------------------------------------------------------------------
# 1. Stale cache from a previous --limit selection is rejected.
# --------------------------------------------------------------------------

def test_stale_cache_from_different_limit_is_rejected(tmp_path, base_config):
    manifest = _synthetic_manifest()
    cache_path = tmp_path / "features.csv"

    working_10 = splitting.select_limited_sample(manifest, limit=6, config=base_config)
    feature_cache.save_feature_cache(_fake_features_for(working_10), working_10, cache_path)

    working_15 = splitting.select_limited_sample(manifest, limit=10, config=base_config)
    result = feature_cache.load_feature_cache_if_valid(working_15, cache_path)
    assert result is None


def test_old_cache_with_no_sidecar_is_rejected_not_trusted(tmp_path, base_config):
    """Reproduces the exact reported scenario: a cache written by an
    older version of the pipeline (before cache-provenance checking
    existed) has no .meta.json sidecar at all — it must be treated as
    stale, never silently reused just because the CSV exists.
    """
    manifest = _synthetic_manifest()
    working = splitting.select_limited_sample(manifest, limit=6, config=base_config)
    cache_path = tmp_path / "features.csv"
    _fake_features_for(working).to_csv(cache_path, index=False)  # no sidecar written

    result = feature_cache.load_feature_cache_if_valid(working, cache_path)
    assert result is None


# --------------------------------------------------------------------------
# 2. Cache containing the wrong sample_ids is rejected.
# --------------------------------------------------------------------------

def test_cache_with_wrong_sample_ids_rejected_despite_matching_row_count(tmp_path, base_config):
    manifest = _synthetic_manifest()
    working = splitting.select_limited_sample(manifest, limit=6, config=base_config)

    # Build a cache claiming (via a forged sidecar) to match `working`,
    # but whose actual CSV content has different sample_ids of the same
    # count - this must be rejected as a corruption/tampering case even
    # though row COUNT alone would look fine.
    cache_path = tmp_path / "features.csv"
    wrong_rows = manifest[~manifest["sample_id"].isin(working["sample_id"])].head(len(working))
    _fake_features_for(wrong_rows).to_csv(cache_path, index=False)
    forged_meta = {
        "manifest_fingerprint": feature_cache.compute_manifest_fingerprint(working),
        "n_manifest_rows": len(working),
        "sample_ids": sorted(working["sample_id"].tolist()),
        "saved_at_unix": 0,
    }
    feature_cache._meta_path(cache_path).write_text(json.dumps(forged_meta), encoding="utf-8")

    result = feature_cache.load_feature_cache_if_valid(working, cache_path)
    assert result is None


# --------------------------------------------------------------------------
# 3. Cache with incomplete sample coverage is rejected.
# --------------------------------------------------------------------------

def test_cache_missing_some_sample_ids_is_rejected(tmp_path, base_config):
    manifest = _synthetic_manifest()
    working = splitting.select_limited_sample(manifest, limit=8, config=base_config)

    cache_path = tmp_path / "features.csv"
    feature_cache.save_feature_cache(_fake_features_for(working), working, cache_path)

    # Simulate a partially-written/truncated cache CSV (e.g. an
    # interrupted extraction run) - sidecar still claims full coverage.
    truncated = pd.read_csv(cache_path).iloc[:-2]
    truncated.to_csv(cache_path, index=False)

    result = feature_cache.load_feature_cache_if_valid(working, cache_path)
    assert result is None


# --------------------------------------------------------------------------
# 4. Valid cache is reused.
# --------------------------------------------------------------------------

def test_valid_matching_cache_is_reused(tmp_path, base_config):
    manifest = _synthetic_manifest()
    working = splitting.select_limited_sample(manifest, limit=8, config=base_config)
    cache_path = tmp_path / "features.csv"

    features = _fake_features_for(working)
    feature_cache.save_feature_cache(features, working, cache_path)

    result = feature_cache.load_feature_cache_if_valid(working, cache_path)
    assert result is not None
    assert set(result["sample_id"]) == set(working["sample_id"])
    assert len(result) == len(working)


# --------------------------------------------------------------------------
# 5. Full 455-row-equivalent manifest never accidentally uses a small
#    --limit cache.
# --------------------------------------------------------------------------

def test_full_manifest_never_uses_a_limited_cache(tmp_path, base_config):
    manifest = _synthetic_manifest(n_dementia=40, n_control=40)
    working_small = splitting.select_limited_sample(manifest, limit=6, config=base_config)
    cache_path = tmp_path / "features.csv"
    feature_cache.save_feature_cache(_fake_features_for(working_small), working_small, cache_path)

    result = feature_cache.load_feature_cache_if_valid(manifest, cache_path)  # full manifest, no limit
    assert result is None


def test_full_manifest_cache_round_trips_correctly(tmp_path, base_config):
    manifest = _synthetic_manifest(n_dementia=40, n_control=40)
    cache_path = tmp_path / "features.csv"
    features = _fake_features_for(manifest)
    feature_cache.save_feature_cache(features, manifest, cache_path)

    result = feature_cache.load_feature_cache_if_valid(manifest, cache_path)
    assert result is not None
    assert len(result) == len(manifest)


# --------------------------------------------------------------------------
# 6 & 7. Balanced --limit selection still works; participant grouping
# remains intact end-to-end through the cache round trip.
# --------------------------------------------------------------------------

def test_balanced_limit_selection_still_works_with_cache_layer(tmp_path, base_config):
    manifest = _synthetic_manifest(n_dementia=30, n_control=30)
    working = splitting.select_limited_sample(manifest, limit=10, config=base_config)
    assert set(working["label"].unique()) == {0, 1}

    cache_path = tmp_path / "features.csv"
    feature_cache.save_feature_cache(_fake_features_for(working), working, cache_path)
    reloaded = feature_cache.load_feature_cache_if_valid(working, cache_path)

    assert set(reloaded["label"].unique()) == {0, 1}


def test_participant_grouping_intact_through_cache_round_trip(tmp_path, base_config):
    manifest = _synthetic_manifest(n_dementia=30, n_control=30)
    working = splitting.select_limited_sample(manifest, limit=12, config=base_config)
    cache_path = tmp_path / "features.csv"
    feature_cache.save_feature_cache(_fake_features_for(working), working, cache_path)
    reloaded = feature_cache.load_feature_cache_if_valid(working, cache_path)

    # Every recording of every participant present must still be there -
    # the cache layer must not have silently dropped/split any participant.
    for pid in working["participant_id"].unique():
        expected = set(working.loc[working["participant_id"] == pid, "sample_id"])
        actual = set(reloaded.loc[reloaded["participant_id"] == pid, "sample_id"])
        assert expected == actual
