"""
End-to-end pipeline wiring smoke test (Stage 4).

Uses clearly-labelled SYNTHETIC WAV files and hand-written transcripts to
verify that preprocessing -> acoustic/temporal features -> linguistic
features -> semantic features (with a fake embedding model, since
sentence-transformers/torch is unavailable in this sandbox — see
src/features/semantic_features.py) -> feature fusion are wired together
correctly end-to-end.

THIS IS AN ENGINEERING SMOKE TEST OF PIPELINE WIRING ONLY. It uses
synthetic sine-wave audio, not real speech, and a fake embedding model. It
must never be cited as evidence about model performance, feature validity,
or any property of real speech data — see docs/experiments.md.

Whisper transcription itself is mocked out (a fixed transcript string is
supplied directly) because openai-whisper/torch could not be installed in
this development sandbox (see src/speech/transcription.py docstring for
the verified reason). The rest of the pipeline — preprocessing through
fusion — runs for real.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.data import preprocessing
from src.features import acoustic_features, temporal_features, linguistic_features, semantic_features, feature_fusion

try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except Exception:
    _NLP = None
    _SPACY_AVAILABLE = False


class _FakeEmbeddingModel:
    """Deterministic stand-in for a SentenceTransformer — used ONLY because
    the real sentence-transformers/torch dependency could not be installed
    in this sandbox (see src/features/semantic_features.py docstring).
    Produces a fixed-size embedding derived from sentence length so
    different sentences get different (but reproducible) vectors.
    """

    def encode(self, sentences, convert_to_numpy=True):
        rng = np.random.default_rng(0)
        return np.stack([
            rng.normal(loc=len(s), scale=0.1, size=8).astype(np.float32)
            for s in sentences
        ])


AUDIO_CONFIG = {
    "audio": {
        "target_sample_rate": 16000,
        "mono": True,
        "min_duration_seconds": 1.0,
        "max_duration_seconds": 30.0,
        "normalize": True,
        "clipping_threshold": 0.99,
    },
    "temporal": {"silence_threshold_db": -40.0, "min_pause_duration_seconds": 0.3},
}


def _make_synthetic_wav(path, seed):
    """Write a clearly-synthetic WAV file: a tone with one pause in the
    middle, with parameters derived from `seed` so different samples are
    not bit-identical.
    """
    rng = np.random.default_rng(seed)
    sr = 16000
    freq = 120.0 + seed * 15.0
    t1 = np.linspace(0, 1.2, int(1.2 * sr), endpoint=False)
    speech1 = (0.25 * np.sin(2 * np.pi * freq * t1)).astype(np.float32)
    pause = np.zeros(int(0.4 * sr), dtype=np.float32)
    t2 = np.linspace(0, 1.0, int(1.0 * sr), endpoint=False)
    speech2 = (0.25 * np.sin(2 * np.pi * freq * t2)).astype(np.float32)
    noise = rng.normal(scale=0.005, size=speech1.shape[0] + pause.shape[0] + speech2.shape[0]).astype(np.float32)
    audio = np.concatenate([speech1, pause, speech2]) + noise
    sf.write(str(path), audio, sr)
    return path


@pytest.mark.skipif(not _SPACY_AVAILABLE, reason="en_core_web_sm spaCy model not available in this environment")
def test_end_to_end_synthetic_smoke_test(tmp_path):
    """Wire the full Stage 4 pipeline together for 3 synthetic samples
    across both classes and confirm a valid, leakage-safe feature table
    comes out the other end. NOT a claim about real-world performance.
    """
    synthetic_transcripts = {
        "sample_0": "I went to the store yesterday. I bought some bread.",
        "sample_1": "Um, I, uh, don't really remember what happened.",
        "sample_2": "",  # simulate a near-silent recording with no detected speech
    }
    labels = {"sample_0": 0, "sample_1": 1, "sample_2": 1}
    participants = {"sample_0": "person_a", "sample_1": "person_b", "sample_2": "person_b"}

    per_sample_rows = []
    for i, sample_id in enumerate(["sample_0", "sample_1", "sample_2"]):
        wav_path = _make_synthetic_wav(tmp_path / f"{sample_id}.wav", seed=i)

        # Stage: preprocessing
        loaded = preprocessing.load_and_normalize_audio(wav_path, AUDIO_CONFIG)
        assert loaded.sample_rate == 16000

        # Stage: acoustic + temporal features (transcription mocked; see
        # module docstring)
        acoustic = acoustic_features.extract_acoustic_features(loaded.audio, loaded.sample_rate, {})
        temporal = temporal_features.extract_temporal_features(loaded.audio, loaded.sample_rate, None, AUDIO_CONFIG)

        # Stage: linguistic + semantic features from the (mocked) transcript
        transcript = synthetic_transcripts[sample_id]
        linguistic = linguistic_features.extract_linguistic_features(transcript, _NLP)
        semantic = semantic_features.extract_semantic_features(transcript, _FakeEmbeddingModel(), {})

        row = {
            "sample_id": sample_id,
            "participant_id": participants[sample_id],
            "label": labels[sample_id],
            "original_condition": "dementia" if labels[sample_id] == 1 else "none",
            "source_group": "dementia" if labels[sample_id] == 1 else "control",
            **acoustic,
            **temporal,
            **linguistic,
            **semantic,
        }
        per_sample_rows.append(row)

    # Stage: fusion
    table = feature_fusion.build_feature_table(per_sample_rows, {})
    assert len(table) == 3
    X, feature_names = feature_fusion.get_feature_matrix(table)
    assert X.shape[0] == 3
    assert X.shape[1] == len(feature_fusion.ALL_FEATURE_NAMES)

    # The empty-transcript sample should show up as genuinely empty, not
    # silently zero-filled as if it had content.
    empty_row = table[table["sample_id"] == "sample_2"].iloc[0]
    assert empty_row["is_empty_transcript"] == 1.0
    assert empty_row["semantic_is_empty_transcript"] == 1.0

    # Preprocessing pipeline should fit on this synthetic "training fold"
    # and transform without error (NaNs from e.g. undetected pitch are
    # expected and must be handled by the imputer, not crash it).
    pipeline = preprocessing.build_preprocessing_pipeline({})
    pipeline.fit(X)
    X_transformed = pipeline.transform(X)
    assert np.isfinite(X_transformed).all()

    # No label leakage: label/participant_id/sample_id must not appear in
    # the feature matrix at all.
    for forbidden in ("label", "participant_id", "sample_id", "original_condition"):
        assert forbidden not in X.columns

    # Participant-level grouping is preserved through to the table (so
    # src/data/splitting.assign_cv_folds could be applied on top of this
    # without re-deriving participant identity).
    assert table.loc[table["sample_id"] == "sample_1", "participant_id"].iloc[0] == "person_b"
    assert table.loc[table["sample_id"] == "sample_2", "participant_id"].iloc[0] == "person_b"
