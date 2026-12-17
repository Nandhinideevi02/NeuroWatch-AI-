"""
Acoustic feature extraction (Librosa) — Stage 4 implementation.

Extracts frame-level spectral/prosodic descriptors and aggregates them into
per-recording summary statistics (mean/std/min/max), per Section 15 of the
master spec.

CONFOUND WARNING (carried over from the Stage 1/2 scaffold docstring, not
removed by this implementation): DementiaNet audio is scraped from
heterogeneous YouTube sources — varied microphones, recording eras,
broadcast compression/EQ, and background noise/music in some clips. Every
feature in FEATURE_NAMES below is a genuine acoustic measurement, but none
of them are validated clinical biomarkers on this dataset; recording-
condition confounds (e.g. a systematically different average recording era
between the dementia and control groups) could correlate with the label for
reasons that have nothing to do with speech pathology. This is a limitation
to report, not a property to engineer around invisibly.

Public interface:
    extract_acoustic_features(audio, sample_rate, config) -> dict[str, float]
    FEATURE_NAMES: list[str]  (populated at import time, deterministic order)
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

_N_MFCC = 13
_STATS = ("mean", "std", "min", "max")

# Deterministic feature name list, built once at import time so
# feature_fusion.py has a stable column order to depend on.
FEATURE_NAMES: list[str] = []
for _i in range(_N_MFCC):
    for _s in _STATS:
        FEATURE_NAMES.append(f"mfcc{_i + 1}_{_s}")
for _base in ("pitch_f0", "rms_energy", "zero_crossing_rate",
              "spectral_centroid", "spectral_bandwidth", "spectral_rolloff"):
    for _s in _STATS:
        FEATURE_NAMES.append(f"{_base}_{_s}")
for _band in range(7):  # librosa's default 7 spectral-contrast bands
    for _s in _STATS:
        FEATURE_NAMES.append(f"spectral_contrast_band{_band}_{_s}")
FEATURE_NAMES.append("voiced_fraction")


def _agg(values: np.ndarray, prefix: str, out: Dict[str, float]) -> None:
    """Fill mean/std/min/max stats for a 1D array into `out`, using NaN
    (not 0.0) when the array is empty, so downstream imputation can
    distinguish "no data" from "measured as zero".
    """
    if values.size == 0 or not np.isfinite(values).any():
        for s in _STATS:
            out[f"{prefix}_{s}"] = float("nan")
        return
    finite = values[np.isfinite(values)]
    out[f"{prefix}_mean"] = float(np.mean(finite))
    out[f"{prefix}_std"] = float(np.std(finite))
    out[f"{prefix}_min"] = float(np.min(finite))
    out[f"{prefix}_max"] = float(np.max(finite))


def extract_acoustic_features(audio: np.ndarray, sample_rate: int, config: dict) -> Dict[str, float]:
    """Extract aggregated acoustic features from a mono audio signal.

    Args:
        audio: 1D float array (mono), typically the output of
            src.data.preprocessing.load_and_normalize_audio(...).audio.
        sample_rate: sample rate of `audio` in Hz.
        config: full project config (currently unused directly here, but
            accepted for interface consistency with the other extractors
            and in case future acoustic-feature parameters become
            configurable).

    Returns:
        Dict mapping every name in FEATURE_NAMES to a float. Uses NaN
        (never a silently-invented 0.0) for any statistic that could not
        be computed (e.g. pitch on audio with no detectable voiced frames).

    Raises:
        ValueError: if `audio` is empty.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("extract_acoustic_features() received empty audio.")

    out: Dict[str, float] = {}

    # --- MFCCs ---
    n_fft = min(2048, max(256, int(2 ** np.floor(np.log2(max(audio.size, 256))))))
    hop_length = n_fft // 4
    try:
        mfcc = librosa.feature.mfcc(
            y=audio, sr=sample_rate, n_mfcc=_N_MFCC, n_fft=n_fft, hop_length=hop_length
        )
        for i in range(_N_MFCC):
            _agg(mfcc[i], f"mfcc{i + 1}", out)
    except Exception as exc:
        logger.warning("MFCC extraction failed (%s); filling NaN.", exc)
        for i in range(_N_MFCC):
            for s in _STATS:
                out[f"mfcc{i + 1}_{s}"] = float("nan")

    # --- Pitch / F0 (pyin: robust monophonic pitch tracker) ---
    try:
        f0, voiced_flag, _ = librosa.pyin(
            audio,
            fmin=float(librosa.note_to_hz("C2")),
            fmax=float(librosa.note_to_hz("C7")),
            sr=sample_rate,
            frame_length=n_fft,
        )
        f0 = np.asarray(f0, dtype=np.float64)
        _agg(f0[~np.isnan(f0)] if f0.size else f0, "pitch_f0", out)
        voiced_flag = np.asarray(voiced_flag, dtype=bool) if voiced_flag is not None else np.array([])
        out["voiced_fraction"] = (
            float(np.mean(voiced_flag)) if voiced_flag.size else float("nan")
        )
    except Exception as exc:
        logger.warning("Pitch (pyin) extraction failed (%s); filling NaN.", exc)
        for s in _STATS:
            out[f"pitch_f0_{s}"] = float("nan")
        out["voiced_fraction"] = float("nan")

    # --- RMS energy ---
    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    _agg(rms, "rms_energy", out)

    # --- Zero-crossing rate ---
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop_length)[0]
    _agg(zcr, "zero_crossing_rate", out)

    # --- Spectral centroid / bandwidth / rolloff ---
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
    _agg(centroid, "spectral_centroid", out)

    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
    _agg(bandwidth, "spectral_bandwidth", out)

    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
    _agg(rolloff, "spectral_rolloff", out)

    # --- Spectral contrast (7 bands by default) ---
    try:
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)
        for band in range(contrast.shape[0]):
            _agg(contrast[band], f"spectral_contrast_band{band}", out)
        # If librosa returned fewer/more bands than FEATURE_NAMES assumes
        # (can happen for very low sample rates), fill any missing names.
        for band in range(contrast.shape[0], 7):
            for s in _STATS:
                out[f"spectral_contrast_band{band}_{s}"] = float("nan")
    except Exception as exc:
        logger.warning("Spectral contrast extraction failed (%s); filling NaN.", exc)
        for band in range(7):
            for s in _STATS:
                out[f"spectral_contrast_band{band}_{s}"] = float("nan")

    # Guarantee every declared feature name is present.
    for name in FEATURE_NAMES:
        out.setdefault(name, float("nan"))

    return out
