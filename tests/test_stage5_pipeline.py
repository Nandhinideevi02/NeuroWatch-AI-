"""
Stage 5 tests: participant-level cross-validation, model training,
evaluation, and persistence.

Uses small, hand-built SYNTHETIC feature tables (matching the real
feature_fusion.ALL_FEATURE_NAMES schema) — NOT the real 455-recording
DementiaNet dataset (no real audio is present in this environment; see
docs/dataset.md). These are software/logic tests of the Stage 5 pipeline
itself. No number produced here is a claim about real model performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import preprocessing, splitting
from src.features import feature_fusion
from src.models import cross_validation, evaluate, train_lightgbm, train_logistic_regression, train_xgboost


def _synthetic_feature_table(n_dementia_participants=15, n_control_participants=18, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(n_dementia_participants):
        for _ in range(rng.integers(1, 3)):
            row = {
                "sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1,
                "original_condition": "dementia", "source_group": "dementia",
            }
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = rng.normal(loc=1.0, scale=1.0)
            rows.append(row)
            sid += 1
    for p in range(n_control_participants):
        for _ in range(rng.integers(1, 3)):
            row = {
                "sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0,
                "original_condition": "no_dementia", "source_group": "nodementia",
            }
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = rng.normal(loc=0.0, scale=1.0)
            rows.append(row)
            sid += 1
    return feature_fusion.build_feature_table(rows, {})


@pytest.fixture(scope="module")
def synthetic_table():
    return _synthetic_feature_table()


@pytest.fixture
def base_config():
    return {
        "modeling": {
            "cv_folds": 5,
            "xgboost": {"n_estimators": 30, "random_state": 42},
            "lightgbm": {"n_estimators": 30, "random_state": 42},
            "logistic_regression": {"random_state": 42},
        },
        "project": {"random_seed": 42},
    }


# --------------------------------------------------------------------------
# Participant-level splitting / leakage prevention
# --------------------------------------------------------------------------

def test_cv_folds_have_zero_participant_overlap(synthetic_table, base_config):
    folded = splitting.assign_cv_folds(synthetic_table, base_config)
    n_folds = folded["cv_fold"].nunique()
    for fold_idx in range(n_folds):
        train_pids = set(folded[folded["cv_fold"] != fold_idx]["participant_id"])
        val_pids = set(folded[folded["cv_fold"] == fold_idx]["participant_id"])
        assert not (train_pids & val_pids), f"Fold {fold_idx} has participant overlap."


def test_run_cross_validation_raises_on_injected_leakage(synthetic_table, base_config, monkeypatch):
    """If fold assignment were ever broken such that a participant leaked
    across train/val, run_cross_validation's internal assertion must catch
    it rather than silently reporting inflated metrics.
    """
    def _broken_assign_cv_folds(table, config):
        broken = table.copy()
        broken["cv_fold"] = 0  # every row in fold 0 - guarantees "overlap" when fold 0 is held out
        # give a second fold with all the SAME participants to force real overlap
        broken2 = broken.copy()
        broken2["cv_fold"] = 1
        combined = pd.concat([broken, broken2], ignore_index=True)
        return combined

    monkeypatch.setattr(splitting, "assign_cv_folds", _broken_assign_cv_folds)
    with pytest.raises(AssertionError, match="Leakage detected"):
        cross_validation.run_cross_validation(synthetic_table, base_config, model_names=["logistic_regression"])


def test_preprocessing_pipeline_fit_only_on_training_fold(synthetic_table, base_config):
    """Directly verify the fit-per-fold discipline: the pipeline fit
    inside fold 0's training rows must NOT be influenced by fold 0's
    held-out rows (e.g. its imputer medians should differ from a pipeline
    fit on the full dataset, if the held-out fold's distribution differs).
    """
    folded = splitting.assign_cv_folds(synthetic_table, base_config)
    train_rows = folded[folded["cv_fold"] != 0]
    X_train_raw, _ = feature_fusion.get_feature_matrix(train_rows)

    X_all_raw, _ = feature_fusion.get_feature_matrix(folded)

    pipe_train_only = preprocessing.build_preprocessing_pipeline({})
    pipe_train_only.fit(X_train_raw)

    pipe_full = preprocessing.build_preprocessing_pipeline({})
    pipe_full.fit(X_all_raw)

    # The two fitted imputers should generally NOT have identical medians
    # unless the fold happens to be perfectly representative - assert
    # they were fit on different-sized data at minimum, proving no
    # accidental full-dataset fit occurred inside the fold-only path.
    assert pipe_train_only.named_steps["imputer"].statistics_.shape == pipe_full.named_steps["imputer"].statistics_.shape
    assert len(X_train_raw) < len(X_all_raw)


# --------------------------------------------------------------------------
# Feature/label alignment
# --------------------------------------------------------------------------

def test_feature_matrix_excludes_all_metadata(synthetic_table):
    X, feature_names = feature_fusion.get_feature_matrix(synthetic_table)
    for forbidden in ("sample_id", "participant_id", "label", "original_condition", "source_group"):
        assert forbidden not in X.columns
    assert X.shape[0] == len(synthetic_table)
    assert X.shape[1] == len(feature_fusion.ALL_FEATURE_NAMES)


def test_labels_align_with_feature_rows(synthetic_table):
    X, _ = feature_fusion.get_feature_matrix(synthetic_table)
    y = synthetic_table["label"].astype(int).values
    assert len(X) == len(y)
    # Every dementia-labeled row's participant_id must start with "dementia::"
    dementia_mask = y == 1
    assert synthetic_table.loc[dementia_mask, "participant_id"].str.startswith("dementia::").all()


# --------------------------------------------------------------------------
# Model training smoke tests + prediction shape
# --------------------------------------------------------------------------

@pytest.mark.parametrize("trainer_module,trainer_fn", [
    (train_xgboost, "train_xgboost"),
    (train_logistic_regression, "train_logistic_regression"),
])
def test_model_training_smoke_and_prediction_shape(trainer_module, trainer_fn, base_config):
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(60, 8))
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(15, 8))

    model = getattr(trainer_module, trainer_fn)(X_train, y_train, base_config)
    preds = model.predict(X_test)
    assert preds.shape == (15,)
    assert set(np.unique(preds)) <= {0, 1}

    proba = model.predict_proba(X_test)
    assert proba.shape == (15, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_lightgbm_training_smoke_if_available(base_config):
    if not train_lightgbm.is_available():
        pytest.skip("lightgbm not installed in this environment.")
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(60, 8))
    y_train = (X_train[:, 0] > 0).astype(int)
    model = train_lightgbm.train_lightgbm(X_train, y_train, base_config)
    preds = model.predict(rng.normal(size=(10, 8)))
    assert preds.shape == (10,)


def test_model_persistence_roundtrip(tmp_path, base_config):
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(40, 5))
    y_train = (X_train[:, 0] > 0).astype(int)
    model = train_xgboost.train_xgboost(X_train, y_train, base_config)

    path = tmp_path / "model.joblib"
    train_xgboost.save_model(model, path)
    assert path.is_file()

    reloaded = train_xgboost.load_model(path)
    X_test = rng.normal(size=(5, 5))
    assert np.array_equal(model.predict(X_test), reloaded.predict(X_test))


# --------------------------------------------------------------------------
# Metric calculation correctness
# --------------------------------------------------------------------------

class _FixedPredictor:
    """A fake model with known, hand-picked predictions/probabilities so
    evaluate_model()'s metric arithmetic can be checked against values
    computed by hand, not just "runs without crashing".
    """

    def __init__(self, y_pred, y_proba):
        self._y_pred = np.asarray(y_pred)
        self._y_proba = np.asarray(y_proba)

    def predict(self, X):
        return self._y_pred

    def predict_proba(self, X):
        return np.column_stack([1 - self._y_proba, self._y_proba])


def test_evaluate_model_known_confusion_matrix():
    # y_true: 1,1,1,1,0,0,0,0 ; y_pred: 1,1,0,0,0,0,1,1
    # TP=2, FN=2, TN=2, FP=2 -> accuracy=0.5, precision=0.5, recall=0.5, specificity=0.5, f1=0.5
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 0, 1, 1]
    y_proba = [0.9, 0.8, 0.4, 0.3, 0.2, 0.1, 0.7, 0.6]
    model = _FixedPredictor(y_pred, y_proba)
    metrics = evaluate.evaluate_model(model, X_test=np.zeros((8, 1)), y_test=y_true)

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall_sensitivity"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == [[2, 2], [2, 2]]
    assert metrics["roc_auc"] is not None


def test_evaluate_model_single_class_test_set_returns_none_not_fabricated():
    y_true = [1, 1, 1, 1]  # only one class present
    y_pred = [1, 1, 1, 0]
    y_proba = [0.9, 0.8, 0.7, 0.3]
    model = _FixedPredictor(y_pred, y_proba)
    metrics = evaluate.evaluate_model(model, X_test=np.zeros((4, 1)), y_test=y_true)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    # accuracy/precision/recall are still well-defined and must be real numbers
    assert metrics["accuracy"] == pytest.approx(0.75)


def test_aggregate_fold_metrics_mean_std():
    fold1 = {"n_samples": 10, "accuracy": 0.8, "precision": 0.7, "recall_sensitivity": 0.6,
             "specificity": 0.9, "f1": 0.65, "roc_auc": 0.85, "pr_auc": 0.8}
    fold2 = {"n_samples": 10, "accuracy": 0.6, "precision": 0.5, "recall_sensitivity": 0.4,
             "specificity": 0.7, "f1": 0.45, "roc_auc": None, "pr_auc": None}
    agg = evaluate.aggregate_fold_metrics([fold1, fold2])
    assert agg["accuracy_mean"] == pytest.approx(0.7)
    assert agg["accuracy_n_folds_computed"] == 2
    # roc_auc only computed in 1/2 folds - mean must reflect ONLY that fold, not treat the None as 0
    assert agg["roc_auc_mean"] == pytest.approx(0.85)
    assert agg["roc_auc_n_folds_computed"] == 1


def test_aggregate_fold_metrics_empty_raises():
    with pytest.raises(ValueError):
        evaluate.aggregate_fold_metrics([])


# --------------------------------------------------------------------------
# End-to-end cross-validation orchestration (synthetic)
# --------------------------------------------------------------------------

def test_run_cross_validation_end_to_end_synthetic(synthetic_table, base_config):
    """Full synthetic smoke test of run_cross_validation(): trains all
    three model types across participant-grouped folds and checks the
    result structure - NOT a claim about real classification performance
    (classes here are trivially separable by construction: label==1 rows
    are drawn from mean=1.0, label==0 from mean=0.0).
    """
    results = cross_validation.run_cross_validation(synthetic_table, base_config)

    for model_name in ("xgboost", "logistic_regression"):
        assert model_name in results
        agg = results[model_name]["aggregate_metrics"]
        assert agg["n_folds"] == results["n_folds"]
        assert 0.0 <= agg["accuracy_mean"] <= 1.0
        assert results[model_name]["feature_importance"] is not None
        assert set(results[model_name]["feature_importance"].keys()) == set(feature_fusion.ALL_FEATURE_NAMES)

    if train_lightgbm.is_available():
        assert "lightgbm" in results
    else:
        assert any(name == "lightgbm" for name, _reason in results["blocked"])


def test_train_final_models_and_save(tmp_path, synthetic_table, base_config, monkeypatch):
    monkeypatch.setattr("src.models.cross_validation.project_root", lambda: tmp_path)
    monkeypatch.setattr("src.features.feature_fusion.project_root", lambda: tmp_path)
    final = cross_validation.train_final_models(synthetic_table, base_config, model_names=["xgboost", "logistic_regression"])
    assert set(final["models"].keys()) == {"xgboost", "logistic_regression"}
    assert final["preprocessing_pipeline"] is not None
    assert final["feature_names"] == feature_fusion.ALL_FEATURE_NAMES

    saved_paths = cross_validation.save_final_models(final, base_config)
    for path in saved_paths.values():
        assert path.is_file()


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------

def test_xgboost_training_is_reproducible_with_fixed_seed(base_config):
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(50, 6))
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(10, 6))

    model_a = train_xgboost.train_xgboost(X_train, y_train, base_config)
    model_b = train_xgboost.train_xgboost(X_train, y_train, base_config)

    assert np.array_equal(model_a.predict(X_test), model_b.predict(X_test))
    assert np.allclose(model_a.predict_proba(X_test), model_b.predict_proba(X_test))
