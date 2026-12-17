"""
Tests for src/features/*.py and src/speech/transcription.py (Stage 4).

Uses synthetic sine-wave audio and hand-written transcripts — NOT real
DementiaNet audio/transcripts (none present in this repository). These are
engineering tests of the extraction/fusion logic and its edge-case
handling, not a source of any scientific claim about speech-feature
validity.

Sentence-transformers/torch and openai-whisper/torch could not be
installed in this development sandbox (see src/features/semantic_features.py
and src/speech/transcription.py module docstrings for the verified reason:
PyTorch's PyPI CPU wheel requires CUDA shared libraries as dependencies,
exceeding this sandbox's disk quota). Tests that require actually loading
those models are skipped with an explicit reason rather than faked; the
deterministic, non-model-dependent parts of those two modules (feature
math given precomputed embeddings, TranscriptionResult/error-handling
shape) are still tested directly below.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.features import acoustic_features, temporal_features, linguistic_features, semantic_features, feature_fusion
from src.speech import transcription

try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _NLP = None
    _SPACY_AVAILABLE = False

try:
    import sentence_transformers  # noqa: F401
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import whisper  # noqa: F401
    _WHISPER_AVAILABLE = True
except Exception:
    _WHISPER_AVAILABLE = False


def _sine_wave(duration_seconds=2.0, sample_rate=16000, freq=150.0, amplitude=0.3):
    t = np.linspace(0, duration_seconds, int(duration_seconds * sample_rate), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32), sample_rate


# --------------------------------------------------------------------------
# Acoustic features
# --------------------------------------------------------------------------

def test_acoustic_features_shape_and_names():
    audio, sr = _sine_wave()
    feats = acoustic_features.extract_acoustic_features(audio, sr, {})
    assert set(feats.keys()) == set(acoustic_features.FEATURE_NAMES)
    assert all(isinstance(v, float) for v in feats.values())


def test_acoustic_features_empty_audio_raises():
    with pytest.raises(ValueError):
        acoustic_features.extract_acoustic_features(np.array([], dtype=np.float32), 16000, {})


def test_acoustic_features_finite_for_normal_audio():
    audio, sr = _sine_wave(duration_seconds=3.0)
    feats = acoustic_features.extract_acoustic_features(audio, sr, {})
    # A clean tone should yield finite MFCC/spectral stats (pitch may be
    # NaN if pyin doesn't detect voicing on a pure tone, which is fine).
    core_keys = [k for k in feats if k.startswith("mfcc1_") or k.startswith("rms_energy")]
    assert all(np.isfinite(feats[k]) for k in core_keys)


# --------------------------------------------------------------------------
# Temporal features
# --------------------------------------------------------------------------

def test_temporal_features_energy_based_detects_pause():
    sr = 16000
    speech1, _ = _sine_wave(1.0, sr)
    silence = np.zeros(int(0.6 * sr), dtype=np.float32)
    speech2, _ = _sine_wave(1.0, sr)
    audio = np.concatenate([speech1, silence, speech2])
    config = {"temporal": {"silence_threshold_db": -40.0, "min_pause_duration_seconds": 0.3}}

    feats = temporal_features.extract_temporal_features(audio, sr, None, config)
    assert set(feats.keys()) == set(temporal_features.FEATURE_NAMES)
    assert feats["pause_count"] >= 1
    assert feats["pause_detection_method"] == 0.0
    assert np.isclose(feats["duration_seconds"], 2.6, atol=0.05)


def test_temporal_features_whisper_segments_preferred():
    sr = 16000
    audio, _ = _sine_wave(2.5, sr)
    segments = [{"start": 0.0, "end": 1.0}, {"start": 1.5, "end": 2.5}]
    config = {"temporal": {"silence_threshold_db": -40.0, "min_pause_duration_seconds": 0.3}}

    feats = temporal_features.extract_temporal_features(audio, sr, segments, config)
    assert feats["pause_detection_method"] == 1.0
    assert feats["pause_count"] == 1
    assert np.isclose(feats["silence_duration_seconds"], 0.5, atol=1e-6)


def test_temporal_features_no_pauses():
    sr = 16000
    audio, _ = _sine_wave(2.0, sr)
    segments = [{"start": 0.0, "end": 2.0}]
    config = {"temporal": {"silence_threshold_db": -40.0, "min_pause_duration_seconds": 0.3}}
    feats = temporal_features.extract_temporal_features(audio, sr, segments, config)
    assert feats["pause_count"] == 0
    assert feats["mean_pause_duration_seconds"] == 0.0
    assert np.isnan(feats["speech_to_silence_ratio"])


# --------------------------------------------------------------------------
# Linguistic features
# --------------------------------------------------------------------------

@pytest.mark.skipif(not _SPACY_AVAILABLE, reason="en_core_web_sm spaCy model not available in this environment")
class TestLinguisticFeatures:
    def test_normal_transcript(self):
        text = "I went to the market. I bought some bread and milk."
        feats = linguistic_features.extract_linguistic_features(text, _NLP)
        assert set(feats.keys()) == set(linguistic_features.FEATURE_NAMES)
        # Alphabetic tokens only: I, went, to, the, market, I, bought, some,
        # bread, and, milk = 11 (punctuation excluded).
        assert feats["word_count"] == 11
        assert feats["sentence_count"] == 2
        assert feats["is_empty_transcript"] == 0.0

    def test_empty_transcript_handled_safely(self):
        feats = linguistic_features.extract_linguistic_features("", _NLP)
        assert feats["is_empty_transcript"] == 1.0
        assert feats["word_count"] == 0.0
        assert np.isnan(feats["type_token_ratio"])

    def test_whitespace_only_transcript_handled_safely(self):
        feats = linguistic_features.extract_linguistic_features("   \n\t  ", _NLP)
        assert feats["is_empty_transcript"] == 1.0

    def test_repeated_words_detected(self):
        text = "I I went went to the store."
        feats = linguistic_features.extract_linguistic_features(text, _NLP)
        assert feats["repeated_word_ratio"] > 0

    def test_filler_words_detected(self):
        text = "Um, I think, uh, it was fine."
        feats = linguistic_features.extract_linguistic_features(text, _NLP)
        assert feats["filler_word_count"] >= 2


# --------------------------------------------------------------------------
# Semantic features — feature MATH is tested with precomputed embeddings
# (no model load required); model loading itself is skipped in this
# sandbox (see module docstring).
# --------------------------------------------------------------------------

class TestSemanticFeatureMath:
    def test_empty_transcript(self):
        feats = semantic_features.extract_semantic_features("", model=None, config={})
        assert feats["semantic_is_empty_transcript"] == 1.0
        assert feats["semantic_sentence_count"] == 0.0

    def test_single_sentence_has_no_consecutive_similarity(self):
        class _FakeModel:
            def encode(self, sentences, convert_to_numpy=True):
                return np.ones((len(sentences), 4), dtype=np.float32)

        feats = semantic_features.extract_semantic_features("Just one sentence here.", _FakeModel(), {})
        assert feats["semantic_sentence_count"] == 1.0
        assert np.isnan(feats["semantic_mean_consecutive_similarity"])

    def test_identical_sentences_have_similarity_one(self):
        class _FakeModel:
            def encode(self, sentences, convert_to_numpy=True):
                # Every sentence maps to the identical embedding vector.
                return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(sentences), 1))

        text = "This is a test. This is a test. This is a test."
        feats = semantic_features.extract_semantic_features(text, _FakeModel(), {})
        assert feats["semantic_sentence_count"] == 3.0
        assert np.isclose(feats["semantic_mean_consecutive_similarity"], 1.0, atol=1e-5)
        # embedding_variance is the variance of the WHOLE embedding matrix
        # (a measure of overall dispersion across embedding dimensions),
        # not variance across sentences — rows being identical does not
        # make this zero, since the single row [1, 0, 0] itself has
        # non-zero variance (2/9 = 0.2222...).
        assert np.isclose(feats["semantic_embedding_variance"], 2.0 / 9.0, atol=1e-6)

    def test_pca_reducer_fits_only_on_provided_embeddings(self):
        rng = np.random.default_rng(42)
        train_embeddings = rng.normal(size=(20, 10))
        config = {"semantic": {"pca_components": 3}, "project": {"random_seed": 42}}

        reducer = semantic_features.fit_semantic_reducer(train_embeddings, config)
        assert reducer is not None
        assert reducer.n_components_ == 3

        val_embeddings = rng.normal(size=(5, 10))
        transformed = semantic_features.transform_semantic_reducer(val_embeddings, reducer)
        assert transformed.shape == (5, 3)

    def test_no_reduction_when_pca_components_is_none(self):
        config = {"semantic": {"pca_components": None}}
        reducer = semantic_features.fit_semantic_reducer(np.zeros((5, 4)), config)
        assert reducer is None
        embeddings = np.ones((2, 4))
        assert np.array_equal(semantic_features.transform_semantic_reducer(embeddings, reducer), embeddings)

    @pytest.mark.skipif(
        _SENTENCE_TRANSFORMERS_AVAILABLE,
        reason="sentence-transformers IS available; see test_load_sentence_transformer_when_available",
    )
    def test_load_sentence_transformer_raises_clear_error_when_unavailable(self):
        with pytest.raises(ImportError, match="sentence-transformers"):
            semantic_features.load_sentence_transformer({})


# --------------------------------------------------------------------------
# Transcription — model loading is skipped (torch unavailable in this
# sandbox); the surrounding error-handling contract is tested directly.
# --------------------------------------------------------------------------

class TestTranscription:
    @pytest.mark.skipif(
        _WHISPER_AVAILABLE,
        reason="openai-whisper IS available in this environment",
    )
    def test_load_whisper_model_raises_clear_error_when_unavailable(self):
        with pytest.raises(ImportError, match="openai-whisper"):
            transcription.load_whisper_model({})

    def test_transcribe_missing_file_raises(self, tmp_path):
        class _FakeModel:
            def transcribe(self, path, language=None, fp16=False):
                return {"text": "hello", "segments": [], "language": "en"}

        with pytest.raises(FileNotFoundError):
            transcription.transcribe(tmp_path / "nope.wav", _FakeModel(), {"whisper": {}})

    def test_transcribe_handles_internal_whisper_failure_gracefully(self, tmp_path):
        audio_path = tmp_path / "audio.wav"
        audio_path.write_bytes(b"not really audio but the file exists")

        class _FailingModel:
            def transcribe(self, path, language=None, fp16=False):
                raise RuntimeError("simulated Whisper internal failure")

        result = transcription.transcribe(audio_path, _FailingModel(), {"whisper": {}})
        assert result.succeeded is False
        assert "simulated Whisper internal failure" in result.error_message
        assert result.text == ""

    def test_transcribe_empty_result_is_not_treated_as_failure(self, tmp_path):
        audio_path = tmp_path / "silent.wav"
        audio_path.write_bytes(b"placeholder")

        class _SilentModel:
            def transcribe(self, path, language=None, fp16=False):
                return {"text": "", "segments": [], "language": "en"}

        result = transcription.transcribe(audio_path, _SilentModel(), {"whisper": {}})
        assert result.succeeded is True
        assert result.text == ""

    def test_transcribe_forces_fp16_false_on_cpu(self, tmp_path):
        audio_path = tmp_path / "audio.wav"
        audio_path.write_bytes(b"placeholder")
        seen = {}

        class _RecordingModel:
            def transcribe(self, path, language=None, fp16=False):
                seen["fp16"] = fp16
                return {"text": "ok", "segments": [], "language": "en"}

        transcription.transcribe(audio_path, _RecordingModel(), {"whisper": {"device": "cpu", "fp16": True}})
        assert seen["fp16"] is False


# --------------------------------------------------------------------------
# Feature fusion
# --------------------------------------------------------------------------

def _dummy_sample(sample_id, participant_id, label):
    row = {
        "sample_id": sample_id,
        "participant_id": participant_id,
        "label": label,
        "original_condition": "dementia" if label == 1 else "none",
        "source_group": "dementia" if label == 1 else "control",
    }
    for name in feature_fusion.ALL_FEATURE_NAMES:
        row[name] = 0.5
    return row


def test_build_feature_table_basic():
    samples = [_dummy_sample("s1", "p1", 1), _dummy_sample("s2", "p2", 0)]
    table = feature_fusion.build_feature_table(samples, {})
    assert len(table) == 2
    assert list(table.columns[:5]) == feature_fusion.METADATA_COLUMNS
    assert all(name in table.columns for name in feature_fusion.ALL_FEATURE_NAMES)


def test_build_feature_table_rejects_missing_sample_id():
    bad = _dummy_sample("s1", "p1", 1)
    bad["sample_id"] = None
    with pytest.raises(ValueError, match="sample_id"):
        feature_fusion.build_feature_table([bad], {})


def test_build_feature_table_rejects_missing_participant_id():
    bad = _dummy_sample("s1", "p1", 1)
    bad["participant_id"] = None
    with pytest.raises(ValueError, match="participant_id"):
        feature_fusion.build_feature_table([bad], {})


def test_build_feature_table_rejects_duplicate_sample_ids():
    samples = [_dummy_sample("s1", "p1", 1), _dummy_sample("s1", "p2", 0)]
    with pytest.raises(ValueError, match="duplicate sample_id"):
        feature_fusion.build_feature_table(samples, {})


def test_build_feature_table_empty_raises():
    with pytest.raises(ValueError):
        feature_fusion.build_feature_table([], {})


def test_get_feature_matrix_excludes_metadata_and_label():
    samples = [_dummy_sample("s1", "p1", 1), _dummy_sample("s2", "p2", 0)]
    table = feature_fusion.build_feature_table(samples, {})
    X, feature_names = feature_fusion.get_feature_matrix(table)
    for forbidden in feature_fusion.METADATA_COLUMNS:
        assert forbidden not in X.columns
    assert feature_names == feature_fusion.ALL_FEATURE_NAMES
    assert X.shape == (2, len(feature_fusion.ALL_FEATURE_NAMES))


def test_save_feature_schema_writes_json(tmp_path):
    config = {"paths": {"models_dir": str(tmp_path / "models")}}
    feature_fusion.save_feature_schema(["a", "b", "c"], config)
    out_file = tmp_path / "models" / "feature_names.json"
    assert out_file.is_file()
    import json
    assert json.loads(out_file.read_text()) == ["a", "b", "c"]
