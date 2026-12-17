"""
Audio preprocessing pipeline — Stage 4 implementation.

Public interface:

    load_and_normalize_audio(path, config) -> AudioLoadResult
        Loads audio (any format librosa/soundfile can read), converts to
        mono if config.audio.mono, resamples to config.audio.target_sample_rate,
        peak-normalizes to config.audio.clipping_threshold, and validates
        duration bounds (config.audio.min_duration_seconds /
        max_duration_seconds). Raises AudioLoadError (not a bare exception)
        for corrupted / empty / silent / too-short / too-long audio, with a
        message that says exactly which check failed.

        The RAW (pre-normalization, pre-resample) audio and its original
        sample rate are preserved on the returned AudioLoadResult so that
        downstream feature code can choose which representation it needs
        rather than the loader silently discarding information.

    build_preprocessing_pipeline(config) -> sklearn.pipeline.Pipeline
        Builds the tabular-feature preprocessing pipeline (imputation +
        scaling) applied AFTER feature extraction/fusion, before
        XGBoost/LightGBM. This is exposed as an UNFITTED Pipeline —
        callers MUST call .fit() only on the training fold and .transform()
        on validation/test folds, never .fit_transform() on the whole
        dataset, to avoid leaking validation-fold statistics into training
        (Section 18 of the master spec). This module does not fit anything
        itself.

Design notes:
    - "Normalize" here means peak amplitude normalization (scale so the
      loudest sample reaches config.audio.clipping_threshold), which is an
      audio-engineering operation, distinct from the statistical
      standardization done by build_preprocessing_pipeline() on tabular
      features later. Conflating the two would be a common beginner
      mistake this module deliberately avoids.
    - librosa.load already handles resampling and mono-mixdown internally,
      but we load at the ORIGINAL sample rate first and resample explicitly
      so that the "was this file resampled, and from what rate" fact is
      logged rather than silently invisible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class AudioLoadError(ValueError):
    """Raised when audio cannot be loaded or fails a validation check.

    Distinct from a bare ValueError/OSError so callers (and tests) can
    catch preprocessing-specific failures without also swallowing
    unrelated bugs.
    """


@dataclass
class AudioLoadResult:
    """Result of load_and_normalize_audio().

    Attributes:
        audio: processed audio (mono if configured, resampled, normalized),
            ready for feature extraction / Whisper.
        sample_rate: the sample rate of `audio` (== config target rate).
        raw_audio: the audio as originally decoded, BEFORE mono-mixdown,
            resampling, or normalization — preserved per the audit
            requirement not to silently discard the original signal.
        raw_sample_rate: the sample rate `raw_audio` was decoded at.
        duration_seconds: duration of `audio` (== duration of raw_audio;
            resampling/normalization do not change duration).
        source_path: the path that was loaded, for logging/traceability.
    """

    audio: np.ndarray
    sample_rate: int
    raw_audio: np.ndarray
    raw_sample_rate: int
    duration_seconds: float
    source_path: Path


def _peak_normalize(audio: np.ndarray, clipping_threshold: float) -> np.ndarray:
    """Scale `audio` so its peak absolute amplitude equals clipping_threshold.

    Silent (all-zero) audio is returned unchanged (nothing to scale) rather
    than raising a divide-by-zero error here — silence is instead caught
    explicitly as a validation error in load_and_normalize_audio() with a
    clearer message.
    """
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak == 0.0:
        return audio
    return audio * (clipping_threshold / peak)


def load_and_normalize_audio(path: Path, config: dict) -> AudioLoadResult:
    """Load, validate, and normalize a single audio file.

    Raises:
        AudioLoadError: if the file does not exist, cannot be decoded, is
            empty/silent, or falls outside
            [min_duration_seconds, max_duration_seconds].
    """
    import librosa
    import soundfile as sf

    path = Path(path)
    audio_cfg = config.get("audio", {})
    target_sr = int(audio_cfg.get("target_sample_rate", 16000))
    mono = bool(audio_cfg.get("mono", True))
    min_duration = float(audio_cfg.get("min_duration_seconds", 2.0))
    max_duration = float(audio_cfg.get("max_duration_seconds", 600.0))
    clipping_threshold = float(audio_cfg.get("clipping_threshold", 0.99))
    normalize = bool(audio_cfg.get("normalize", True))

    if not path.is_file():
        raise AudioLoadError(f"Audio file not found: {path}")

    try:
        raw_audio, raw_sr = sf.read(str(path), always_2d=False)
    except Exception:
        # Fall back to librosa's decoder (handles formats soundfile can't,
        # e.g. some mp3/m4a encodings depending on the installed backend).
        try:
            raw_audio, raw_sr = librosa.load(str(path), sr=None, mono=False)
        except Exception as exc:
            raise AudioLoadError(
                f"Could not decode audio file {path}: {exc}"
            ) from exc

    raw_audio = np.asarray(raw_audio, dtype=np.float32)

    if raw_audio.size == 0:
        raise AudioLoadError(f"Audio file is empty (0 samples): {path}")

    if not np.isfinite(raw_audio).all():
        raise AudioLoadError(
            f"Audio file contains NaN/Inf samples (corrupted decode?): {path}"
        )

    # soundfile/librosa may return (n_samples, n_channels) or
    # (n_channels, n_samples) depending on backend/version — normalize to
    # channels-first for librosa.to_mono, which expects shape (channels, n).
    working = raw_audio
    if working.ndim == 2:
        # Heuristic: audio is almost always far longer than it has channels.
        if working.shape[0] < working.shape[1]:
            working_channels_first = working
        else:
            working_channels_first = working.T
        if mono:
            working = librosa.to_mono(working_channels_first)
        else:
            working = working_channels_first

    duration_seconds = working.shape[-1] / float(raw_sr)

    if duration_seconds < min_duration:
        raise AudioLoadError(
            f"Audio too short ({duration_seconds:.2f}s < "
            f"{min_duration:.2f}s minimum): {path}"
        )
    if duration_seconds > max_duration:
        raise AudioLoadError(
            f"Audio too long ({duration_seconds:.2f}s > "
            f"{max_duration:.2f}s maximum): {path}"
        )

    peak_amplitude = float(np.max(np.abs(working))) if working.size else 0.0
    if peak_amplitude == 0.0:
        raise AudioLoadError(f"Audio is completely silent (all-zero signal): {path}")

    processed = working
    if raw_sr != target_sr:
        processed = librosa.resample(
            processed.astype(np.float32), orig_sr=raw_sr, target_sr=target_sr
        )
        logger.info(
            "Resampled %s from %d Hz to %d Hz.", path.name, raw_sr, target_sr
        )
    processed_sr = target_sr

    if normalize:
        processed = _peak_normalize(processed.astype(np.float32), clipping_threshold)

    logger.info(
        "Loaded %s: duration=%.2fs, raw_sr=%dHz, processed_sr=%dHz, "
        "mono=%s, normalized=%s.",
        path.name, duration_seconds, raw_sr, processed_sr, mono, normalize,
    )

    return AudioLoadResult(
        audio=processed.astype(np.float32),
        sample_rate=processed_sr,
        raw_audio=raw_audio,
        raw_sample_rate=int(raw_sr),
        duration_seconds=duration_seconds,
        source_path=path,
    )


def build_preprocessing_pipeline(config: dict) -> "Any":
    """Build the UNFITTED tabular feature preprocessing pipeline.

    Steps: median imputation (robust to outlier feature values from noisy
    acoustic extraction) -> standard scaling. PCA is intentionally NOT
    included here for the main feature matrix — dimensionality reduction
    of embeddings is handled separately and only within
    src/features/semantic_features.py's fit-on-train-fold-only interface,
    per Section 14 of the master spec.

    Callers MUST do:
        pipeline = build_preprocessing_pipeline(config)
        pipeline.fit(X_train)                 # training fold ONLY
        X_train_t = pipeline.transform(X_train)
        X_val_t = pipeline.transform(X_val)    # never re-fit on validation
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        steps=[
            # keep_empty_features=True is load-bearing: if an entire
            # feature group is unavailable (e.g. linguistic/semantic
            # columns are 100% NaN because Whisper/sentence-transformers
            # aren't installed — the actual current state of this
            # project's environment, see docs/dataset.md), scikit-learn's
            # SimpleImputer SILENTLY DROPS all-NaN columns by default,
            # changing the output's column count and breaking every
            # caller that assumes output columns == input columns
            # (src.models.cross_validation, src.experiments.ablation).
            # keep_empty_features=True instead imputes those columns with
            # 0.0, preserving alignment - such an all-zero column
            # contributes no signal to any downstream model, which is the
            # correct behavior for a genuinely-missing feature group.
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
