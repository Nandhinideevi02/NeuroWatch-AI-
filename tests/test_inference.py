"""
Tests for src/inference/predict.py — Stage 6 real-time inference.

Uses a real trained model (fit on small synthetic feature data) and a
real synthetic WAV file (sine wave, not real speech) to verify the full
inference wiring end-to-end. No claim about real classification accuracy
is made anywhere here.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from src.features import feature_fusion
from src.inference import predict
from src.models import cross_validation


def _synthetic_table(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for p in range(15):
        for _ in range(rng.integers(1, 3)):
            row = {"sample_id": f"s{sid}", "participant_id": f"dementia::p{p}", "label": 1,
                   "original_condition": "dementia", "source_group": "dementia"}
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = rng.normal(1.0, 1.0)
            rows.append(row); sid += 1
    for p in range(18):
        for _ in range(rng.integers(1, 3)):
            row = {"sample_id": f"s{sid}", "participant_id": f"control::p{p}", "label": 0,
                   "original_condition": "no_dementia", "source_group": "nodementia"}
            for name in feature_fusion.ALL_FEATURE_NAMES:
                row[name] = rng.normal(0.0, 1.0)
            rows.append(row); sid += 1
    return feature_fusion.build_feature_table(rows, {})


@pytest.fixture
def trained_artifacts_config(tmp_path, monkeypatch):
    monkeypatch.setattr("src.models.cross_validation.project_root", lambda: tmp_path)
    monkeypatch.setattr("src.features.feature_fusion.project_root", lambda: tmp_path)
    monkeypatch.setattr("src.inference.predict.project_root", lambda: tmp_path)

    table = _synthetic_table()
    config = {
        "modeling": {"cv_folds": 5, "xgboost": {"n_estimators": 20, "random_state": 42}, "inference_model": "xgboost"},
        "project": {"random_seed": 42},
        "paths": {"models_dir": "models"},
        "audio": {"target_sample_rate": 16000, "mono": True, "min_duration_seconds": 1.0,
                   "max_duration_seconds": 30.0, "normalize": True, "clipping_threshold": 0.99},
        "temporal": {"silence_threshold_db": -40.0, "min_pause_duration_seconds": 0.3},
    }
    final = cross_validation.train_final_models(table, config, model_names=["xgboost"])
    cross_validation.save_final_models(final, config)
    return config, tmp_path


def _make_wav(path, seconds=3.0, sr=16000, freq=150.0):
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    audio = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), audio, sr)
    return path


def test_load_inference_artifacts_missing_model_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("src.inference.predict.project_root", lambda: tmp_path)
    config = {"modeling": {"inference_model": "xgboost"}, "paths": {"models_dir": "models"}}
    with pytest.raises(FileNotFoundError, match="trained model"):
        predict.load_inference_artifacts(config)


def test_predict_single_recording_end_to_end(trained_artifacts_config, tmp_path):
    config, _ = trained_artifacts_config
    artifacts = predict.load_inference_artifacts(config)
    wav_path = _make_wav(tmp_path / "sample.wav")

    result = predict.predict_single_recording(wav_path, artifacts, config)

    assert result.predicted_label in (0, 1)
    assert result.predicted_class in ("dementia_pattern", "no_dementia_pattern")
    assert 0.0 <= result.probability_dementia_pattern <= 1.0
    assert result.feature_groups_used["acoustic"] is True
    assert result.feature_groups_used["temporal"] is True
    assert "NOT a diagnostic system" in result.disclaimer


def test_predict_uses_correct_feature_group_flags_when_whisper_unavailable(trained_artifacts_config, tmp_path, monkeypatch):
    """In this sandbox, whisper is genuinely unavailable (see
    src/speech/transcription.py docstring) — verify the inference result
    honestly reports linguistic/semantic as unused rather than silently
    treating NaN-filled features as if they were real.
    """
    config, _ = trained_artifacts_config
    artifacts = predict.load_inference_artifacts(config)
    assert artifacts.whisper_model is None  # genuinely unavailable in this environment
    assert artifacts.sentence_transformer is None

    wav_path = _make_wav(tmp_path / "sample2.wav")
    result = predict.predict_single_recording(wav_path, artifacts, config)
    assert result.feature_groups_used["semantic"] is False


def test_predict_invalid_audio_raises_not_silently_predicts(trained_artifacts_config, tmp_path):
    config, _ = trained_artifacts_config
    artifacts = predict.load_inference_artifacts(config)

    from src.data.preprocessing import AudioLoadError
    bad_path = tmp_path / "empty.wav"
    sf.write(str(bad_path), np.zeros(16000, dtype=np.float32), 16000)  # silent audio

    with pytest.raises(AudioLoadError):
        predict.predict_single_recording(bad_path, artifacts, config)


def test_predict_returns_shap_explanation_for_tree_model(trained_artifacts_config, tmp_path):
    config, _ = trained_artifacts_config
    artifacts = predict.load_inference_artifacts(config)
    wav_path = _make_wav(tmp_path / "sample3.wav")
    result = predict.predict_single_recording(wav_path, artifacts, config)
    assert result.top_contributing_features is not None
    assert len(result.top_contributing_features) <= 10
    assert set(result.top_contributing_features.keys()) <= set(artifacts.feature_names)
