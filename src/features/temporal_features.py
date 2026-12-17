"""
Temporal (pause/speech-timing) feature extraction — Stage 4 implementation.

Two detection modes are supported:

    1. Whisper-segment-based (preferred when available): pauses are the
       gaps between consecutive Whisper segment end/start timestamps. This
       is more reliable than energy thresholding because it uses the ASR
       model's own speech/non-speech boundaries.
    2. Energy-threshold fallback: when Whisper segments are not available
       (e.g. transcription failed, or the caller only wants acoustic-only
       pause detection), silence is estimated from frame-level RMS energy
       against config.temporal.silence_threshold_db, with a minimum pause
       length of config.temporal.min_pause_duration_seconds.

ENGINEERING VS. CLINICAL THRESHOLDS (Section 16 of the master spec):
`silence_threshold_db` and `min_pause_duration_seconds` are ENGINEERING
defaults chosen to make energy-based silence detection behave reasonably
across varied recording conditions. They are explicitly NOT clinically
validated pause thresholds from the speech-and-language-pathology
literature, and must never be described as such in documentation or
figures produced from this module's output.

Public interface:
    extract_temporal_features(audio, sample_rate, whisper_segments, config) -> dict[str, float]
    FEATURE_NAMES: list[str]
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

FEATURE_NAMES: list[str] = [
    "duration_seconds",
    "speech_duration_seconds",
    "silence_duration_seconds",
    "pause_count",
    "mean_pause_duration_seconds",
    "max_pause_duration_seconds",
    "std_pause_duration_seconds",
    "speech_to_silence_ratio",
    "pause_rate_per_minute",
    "pause_detection_method",  # 1.0 = whisper_segments, 0.0 = energy_threshold
]


def _pauses_from_segments(segments: Sequence[dict], total_duration: float) -> list[float]:
    """Gaps between consecutive Whisper segments, plus the leading gap
    (start of audio to first segment) and trailing gap (last segment to
    end of audio), since silence at the very start/end is still silence.
    """
    if not segments:
        return [total_duration] if total_duration > 0 else []

    segments = sorted(segments, key=lambda s: s.get("start", 0.0))
    pauses: list[float] = []

    leading = float(segments[0].get("start", 0.0))
    if leading > 0:
        pauses.append(leading)

    for prev, curr in zip(segments, segments[1:]):
        gap = float(curr.get("start", 0.0)) - float(prev.get("end", 0.0))
        if gap > 0:
            pauses.append(gap)

    trailing = total_duration - float(segments[-1].get("end", total_duration))
    if trailing > 0:
        pauses.append(trailing)

    return pauses


def _pauses_from_energy(
    audio: np.ndarray, sample_rate: int, silence_threshold_db: float, min_pause_duration: float
) -> list[float]:
    """Energy-based fallback pause detection using librosa.effects.split,
    which returns the intervals of NON-silent audio; the gaps between them
    (and before the first / after the last) are the pauses.
    """
    import librosa

    if audio.size == 0:
        return []

    top_db = -silence_threshold_db  # librosa's top_db is a positive drop-from-peak value
    intervals = librosa.effects.split(audio, top_db=top_db)
    total_samples = audio.shape[-1]

    pauses_samples: list[int] = []
    if len(intervals) == 0:
        pauses_samples.append(total_samples)
    else:
        if intervals[0][0] > 0:
            pauses_samples.append(intervals[0][0])
        for prev, curr in zip(intervals, intervals[1:]):
            gap = curr[0] - prev[1]
            if gap > 0:
                pauses_samples.append(gap)
        if intervals[-1][1] < total_samples:
            pauses_samples.append(total_samples - intervals[-1][1])

    min_pause_samples = int(min_pause_duration * sample_rate)
    pauses = [p / sample_rate for p in pauses_samples if p >= min_pause_samples]
    return pauses


def extract_temporal_features(
    audio: "Any",
    sample_rate: int,
    whisper_segments: Optional[Sequence[dict]],
    config: dict,
) -> Dict[str, float]:
    """Extract temporal/prosodic timing features for one recording.

    Args:
        audio: 1D mono float array.
        sample_rate: sample rate of `audio` in Hz.
        whisper_segments: list of {"start": float, "end": float, ...} dicts
            from src.speech.transcription.transcribe(), or None/[] if
            transcription failed/was skipped (falls back to energy-based
            detection).
        config: full project config; reads config.temporal.*.

    Returns:
        Dict with every key in FEATURE_NAMES. `pause_detection_method` is
        1.0 if Whisper segments were used, 0.0 if the energy-threshold
        fallback was used, so downstream analysis/reporting can account
        for the mixed methodology rather than treating all pause features
        as measured identically.
    """
    audio = np.asarray(audio, dtype=np.float32)
    total_duration = audio.shape[-1] / float(sample_rate) if audio.size else 0.0

    temporal_cfg = config.get("temporal", {})
    silence_threshold_db = float(temporal_cfg.get("silence_threshold_db", -40.0))
    min_pause_duration = float(temporal_cfg.get("min_pause_duration_seconds", 0.3))

    used_whisper = bool(whisper_segments)
    if used_whisper:
        pauses = _pauses_from_segments(list(whisper_segments), total_duration)
        speech_duration = total_duration - sum(pauses)
    else:
        try:
            pauses = _pauses_from_energy(audio, sample_rate, silence_threshold_db, min_pause_duration)
        except Exception as exc:
            logger.warning("Energy-based pause detection failed (%s); assuming no pauses.", exc)
            pauses = []
        speech_duration = total_duration - sum(pauses)

    silence_duration = sum(pauses)
    speech_duration = max(speech_duration, 0.0)

    out: Dict[str, float] = {
        "duration_seconds": total_duration,
        "speech_duration_seconds": speech_duration,
        "silence_duration_seconds": silence_duration,
        "pause_count": float(len(pauses)),
        "mean_pause_duration_seconds": float(np.mean(pauses)) if pauses else 0.0,
        "max_pause_duration_seconds": float(np.max(pauses)) if pauses else 0.0,
        "std_pause_duration_seconds": float(np.std(pauses)) if pauses else 0.0,
        "speech_to_silence_ratio": (
            speech_duration / silence_duration if silence_duration > 0 else float("nan")
        ),
        "pause_rate_per_minute": (
            (len(pauses) / total_duration) * 60.0 if total_duration > 0 else float("nan")
        ),
        "pause_detection_method": 1.0 if used_whisper else 0.0,
    }
    return out
