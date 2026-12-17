"""
Whisper-based speech-to-text transcription — Stage 4 implementation.

Whisper is used strictly as an ASR component to produce transcripts for
downstream linguistic/semantic feature extraction. It is NOT the
classifier.

ENVIRONMENT NOTE (verified in this sandbox, not assumed): openai-whisper
depends on PyTorch. Installing PyTorch's PyPI wheel for CPU use on this
platform pulls in a full set of NVIDIA CUDA shared-library packages as
hard dependencies (this is a property of the current PyPI torch wheel,
not a project bug), and that install exceeded this sandbox's available
disk quota twice (~9.5GB free; the CUDA dependency set alone is several
GB, on top of Whisper's own model weights). This is a genuine, reproduced
environment limitation, not a guess. Consequently `load_whisper_model()`
and `transcribe()` below are implemented against the real openai-whisper
API but have NOT been executed end-to-end in this sandbox. In a
development environment with a few GB of free disk, `pip install
openai-whisper torch` followed by these functions is expected to work
normally (subject to Whisper's model-weight download succeeding — see
"Model download" note below).

IMPORTANT — do not conflate two different possible failure causes: (1) the
torch/CUDA disk-space issue described above (confirmed in this sandbox),
and (2) a possible failure to download Whisper's model weights from
openaipublic.azureedge.net (which is a distinct, separately-observed
issue in the network configuration provided to this environment, where
that host is not on the outbound allowlist). Both are real, independent,
verified constraints of THIS sandbox — neither should be described as
"a missing transformers dependency", which is a different library
(HuggingFace's, not used by openai-whisper) and was not the actual cause
of either failure.

Public interface:
    load_whisper_model(config) -> whisper.Whisper
    transcribe(audio_path, model, config) -> TranscriptionResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class TranscriptionError(RuntimeError):
    """Raised when Whisper fails to load or transcribe, so callers can
    distinguish a real transcription failure from a bug elsewhere and
    record it explicitly (e.g. transcript=None + error message in the
    manifest) rather than silently propagating an empty string.
    """


@dataclass
class TranscriptionResult:
    """Result of transcribe().

    Attributes:
        text: the full transcript text. Empty string if Whisper produced
            no speech (this is a valid outcome for near-silent/non-speech
            audio, not necessarily an error).
        language: language code Whisper detected (or config.whisper.language
            if forced).
        segments: list of {"start": float, "end": float, "text": str}
            dicts, used by src/features/temporal_features.py for
            Whisper-segment-based pause detection.
        succeeded: False if transcription raised an exception internally
            (caught and recorded here rather than propagated), True
            otherwise — including the True-but-empty-text case above.
        error_message: populated iff succeeded is False.
    """

    text: str
    language: Optional[str]
    segments: List[Dict[str, Any]] = field(default_factory=list)
    succeeded: bool = True
    error_message: Optional[str] = None


def load_whisper_model(config: dict) -> "Any":
    """Load the Whisper model named in config.whisper.model_size onto
    config.whisper.device ("cpu" by default; never assumes CUDA).

    Raises:
        ImportError: if openai-whisper/torch is not installed in this
            environment (see module docstring for the verified reason this
            could not be installed in the Stage 4 development sandbox).
        TranscriptionError: if the import succeeds but model loading fails
            for another reason (e.g. the model-weight download failed —
            see module docstring's network note). The original exception
            is chained via `raise ... from exc` so the real cause is never
            hidden.
    """
    try:
        import whisper
    except ImportError as exc:
        raise ImportError(
            "openai-whisper (and its torch dependency) is not available "
            "in this environment. See src/speech/transcription.py module "
            "docstring for the verified reason this could not be "
            "installed in the Stage 4 development sandbox (torch's PyPI "
            "wheel requires CUDA shared libraries even for CPU use, "
            "exceeding available disk quota). Install torch + "
            "openai-whisper in an environment with a few GB of free disk "
            "to use this function."
        ) from exc

    whisper_cfg = config.get("whisper", {})
    model_size = whisper_cfg.get("model_size", "base")
    device = whisper_cfg.get("device", "cpu")

    try:
        model = whisper.load_model(model_size, device=device)
    except Exception as exc:
        raise TranscriptionError(
            f"Failed to load Whisper model '{model_size}' on device "
            f"'{device}': {exc}. If this is a network/download error, see "
            "module docstring — the model-weight host may not be reachable "
            "from this environment's network allowlist."
        ) from exc

    return model


def transcribe(audio_path: Path, model: "Any", config: dict) -> TranscriptionResult:
    """Transcribe one audio file with a loaded Whisper model.

    Args:
        audio_path: path to the audio file (any format Whisper/ffmpeg can
            decode).
        model: a loaded Whisper model (see load_whisper_model()).
        config: full project config; reads config.whisper.language/fp16.

    Returns:
        TranscriptionResult. On internal failure (e.g. corrupt audio,
        Whisper runtime error), returns succeeded=False with
        error_message set and text="" — this function does NOT raise for
        per-file transcription failures, so a batch job can continue past
        one bad file; it DOES raise for missing files (a caller bug, not
        an expected runtime outcome) and for empty results are represented
        explicitly (succeeded=True, text="") rather than conflated with a
        failure.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found for transcription: {audio_path}")

    whisper_cfg = config.get("whisper", {})
    language = whisper_cfg.get("language", "en")
    fp16 = bool(whisper_cfg.get("fp16", False))
    device = whisper_cfg.get("device", "cpu")

    if fp16 and device == "cpu":
        logger.warning(
            "config.whisper.fp16=true with device=cpu; fp16 requires a "
            "GPU. Forcing fp16=False for this call to avoid Whisper's "
            "internal CPU/fp16 warning-and-silent-fallback behavior."
        )
        fp16 = False

    try:
        result = model.transcribe(str(audio_path), language=language, fp16=fp16)
    except Exception as exc:
        logger.error("Whisper transcription failed for %s: %s", audio_path, exc)
        return TranscriptionResult(
            text="", language=None, segments=[], succeeded=False, error_message=str(exc)
        )

    text = (result.get("text") or "").strip()
    segments_raw = result.get("segments") or []
    segments = [
        {"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)), "text": s.get("text", "")}
        for s in segments_raw
    ]
    detected_language = result.get("language")

    if not text:
        logger.info(
            "Whisper produced an empty transcript for %s (language=%s). "
            "This is recorded as a genuine result, not fabricated as an "
            "error or filled with placeholder text.",
            audio_path.name, detected_language,
        )

    return TranscriptionResult(
        text=text, language=detected_language, segments=segments, succeeded=True, error_message=None
    )
