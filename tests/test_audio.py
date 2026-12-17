"""
Tests for src/data/preprocessing.py (Stage 4).

Uses small, synthetic sine-wave WAV fixtures written to tmp_path — NOT real
DementiaNet audio (none is present in this repository; see data/README.md).
These are engineering smoke tests of the loading/validation/normalization
logic, not a source of any scientific claim.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.data import preprocessing as pp


def _write_wav(path, duration_seconds, sample_rate=16000, freq=150.0, amplitude=0.3, silent=False):
    n_samples = int(duration_seconds * sample_rate)
    if silent or n_samples == 0:
        audio = np.zeros(max(n_samples, 0), dtype=np.float32)
    else:
        t = np.linspace(0, duration_seconds, n_samples, endpoint=False)
        audio = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), audio, sample_rate)
    return path


@pytest.fixture
def audio_config():
    return {
        "audio": {
            "target_sample_rate": 16000,
            "mono": True,
            "min_duration_seconds": 1.0,
            "max_duration_seconds": 10.0,
            "normalize": True,
            "clipping_threshold": 0.99,
        }
    }


def test_load_and_normalize_valid_audio(tmp_path, audio_config):
    path = _write_wav(tmp_path / "valid.wav", duration_seconds=2.0, sample_rate=8000)
    result = pp.load_and_normalize_audio(path, audio_config)

    assert result.sample_rate == 16000  # resampled to target
    assert result.raw_sample_rate == 8000  # original preserved
    assert result.audio.ndim == 1
    assert np.isclose(result.duration_seconds, 2.0, atol=0.05)
    # Peak-normalized to clipping_threshold.
    assert np.isclose(np.max(np.abs(result.audio)), 0.99, atol=1e-3)
    # Raw audio is preserved unmodified (not overwritten by normalization).
    assert not np.isclose(np.max(np.abs(result.raw_audio)), 0.99, atol=1e-3)


def test_load_and_normalize_already_at_target_rate(tmp_path, audio_config):
    path = _write_wav(tmp_path / "native_rate.wav", duration_seconds=1.5, sample_rate=16000)
    result = pp.load_and_normalize_audio(path, audio_config)
    assert result.sample_rate == 16000
    assert result.raw_sample_rate == 16000


def test_load_and_normalize_stereo_to_mono(tmp_path, audio_config):
    sample_rate = 16000
    n_samples = sample_rate * 2
    t = np.linspace(0, 2.0, n_samples, endpoint=False)
    left = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    right = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    stereo = np.stack([left, right], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, sample_rate)

    result = pp.load_and_normalize_audio(path, audio_config)
    assert result.audio.ndim == 1  # mixed down to mono


def test_missing_file_raises(tmp_path, audio_config):
    with pytest.raises(pp.AudioLoadError):
        pp.load_and_normalize_audio(tmp_path / "does_not_exist.wav", audio_config)


def test_empty_audio_raises(tmp_path, audio_config):
    path = _write_wav(tmp_path / "empty.wav", duration_seconds=0.0)
    with pytest.raises(pp.AudioLoadError):
        pp.load_and_normalize_audio(path, audio_config)


def test_silent_audio_raises(tmp_path, audio_config):
    path = _write_wav(tmp_path / "silent.wav", duration_seconds=2.0, silent=True)
    with pytest.raises(pp.AudioLoadError):
        pp.load_and_normalize_audio(path, audio_config)


def test_too_short_audio_raises(tmp_path, audio_config):
    path = _write_wav(tmp_path / "short.wav", duration_seconds=0.3)  # < min_duration_seconds=1.0
    with pytest.raises(pp.AudioLoadError, match="too short"):
        pp.load_and_normalize_audio(path, audio_config)


def test_too_long_audio_raises(tmp_path, audio_config):
    path = _write_wav(tmp_path / "long.wav", duration_seconds=11.0)  # > max_duration_seconds=10.0
    with pytest.raises(pp.AudioLoadError, match="too long"):
        pp.load_and_normalize_audio(path, audio_config)


def test_normalize_disabled(tmp_path, audio_config):
    audio_config["audio"]["normalize"] = False
    path = _write_wav(tmp_path / "quiet.wav", duration_seconds=2.0, amplitude=0.1)
    result = pp.load_and_normalize_audio(path, audio_config)
    assert np.isclose(np.max(np.abs(result.audio)), 0.1, atol=1e-2)


def test_build_preprocessing_pipeline_is_unfitted():
    pipeline = pp.build_preprocessing_pipeline({})
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        pipeline.transform([[1.0, 2.0], [3.0, 4.0]])


def test_build_preprocessing_pipeline_fit_transform_roundtrip():
    pipeline = pp.build_preprocessing_pipeline({})
    X_train = [[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]]
    pipeline.fit(X_train)
    X_val = [[2.0, 3.0]]
    transformed = pipeline.transform(X_val)
    assert transformed.shape == (1, 2)
    assert np.isfinite(transformed).all()


def test_build_preprocessing_pipeline_preserves_columns_when_one_is_entirely_nan():
    """Regression test: scikit-learn's SimpleImputer silently DROPS
    columns that are 100% NaN unless keep_empty_features=True is set —
    this matters here because an entire feature GROUP (e.g. semantic
    features) can legitimately be all-NaN in this project whenever
    Whisper/sentence-transformers are unavailable (the current real state
    of this environment — see docs/dataset.md), and every downstream
    consumer (src.models.cross_validation, src.experiments.ablation)
    assumes output column count == input column count.
    """
    pipeline = pp.build_preprocessing_pipeline({})
    X_train = [[1.0, np.nan, 3.0], [2.0, np.nan, 4.0], [3.0, np.nan, 5.0]]
    pipeline.fit(X_train)
    transformed = pipeline.transform([[9.0, np.nan, 1.0]])
    assert transformed.shape == (1, 3)  # NOT (1, 2) - the all-NaN column must be preserved
    assert np.isfinite(transformed).all()
