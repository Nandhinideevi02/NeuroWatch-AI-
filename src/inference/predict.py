"""
Real-time single-recording inference — Stage 6.

Flow: new audio -> preprocessing -> feature extraction -> feature
alignment (against the exact feature list saved at training time) ->
trained model -> prediction probability -> screening classification ->
explanation (if SHAP + the model type support it).

THIS IS A RESEARCH SCREENING PROTOTYPE. It does not diagnose dementia. See
PredictionResult.disclaimer, which is always populated and must be shown
alongside any prediction.

Public interface:
    load_inference_artifacts(config) -> InferenceArtifacts
    predict_single_recording(audio_path, artifacts, config) -> PredictionResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.data import preprocessing
from src.features import acoustic_features, feature_fusion, linguistic_features, semantic_features, temporal_features
from src.speech import transcription
from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

DISCLAIMER = (
    "NeuroWatch AI is an experimental cognitive-decline screening / risk-"
    "classification research prototype. It is NOT a diagnostic system and "
    "must not be used, or represented, as one. A prediction here reflects "
    "speech characteristics associated with the pattern the model learned "
    "from a limited training dataset, not a clinical assessment. Any "
    "concern about cognitive health should be directed to a qualified "
    "healthcare professional."
)


@dataclass
class InferenceArtifacts:
    model: Any
    model_name: str
    preprocessing_pipeline: Any
    feature_names: List[str]
    nlp: Optional[Any] = None
    whisper_model: Optional[Any] = None
    sentence_transformer: Optional[Any] = None


@dataclass
class PredictionResult:
    predicted_label: int  # 1 = dementia-pattern, 0 = no-dementia-pattern
    predicted_class: str  # "dementia_pattern" | "no_dementia_pattern"
    probability_dementia_pattern: float
    model_name: str
    feature_groups_used: Dict[str, bool]
    top_contributing_features: Optional[Dict[str, float]]
    transcript: str = ""
    disclaimer: str = DISCLAIMER


def load_inference_artifacts(config: dict) -> InferenceArtifacts:
    """Load the final model + preprocessing pipeline + feature list saved
    by src.models.cross_validation.save_final_models() during Stage 5
    training, plus whichever optional feature-extraction dependencies
    (spaCy/Whisper/sentence-transformers) are actually available in this
    environment right now.

    Args:
        config: full project config; reads config.modeling.inference_model
            (which model artifact to load — default "xgboost") and
            config.paths.models_dir.

    Raises:
        FileNotFoundError: if the requested model artifact, preprocessing
            pipeline, or feature list has not been produced yet (i.e.
            Stage 5 training has not been run) — this function never
            fabricates a model.
    """
    import joblib

    models_dir = project_root() / config.get("paths", {}).get("models_dir", "models")
    model_name = config.get("modeling", {}).get("inference_model", "xgboost")

    model_path = models_dir / f"{model_name}_final.joblib"
    pipeline_path = models_dir / "preprocessing_pipeline.joblib"
    feature_names_path = models_dir / "feature_names.json"

    for path, what in [(model_path, "trained model"), (pipeline_path, "preprocessing pipeline"), (feature_names_path, "feature name list")]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Could not find the {what} at {path}. Run Stage 5 training first "
                "(scripts/run_stage5_training.py), which produces these artifacts — "
                "inference cannot fabricate a model to use in their place."
            )

    model = joblib.load(model_path)
    pipeline = joblib.load(pipeline_path)
    import json
    feature_names = json.loads(feature_names_path.read_text())

    nlp = None
    try:
        nlp = linguistic_features.load_spacy_model(config)
    except Exception:
        logger.warning("spaCy model unavailable — linguistic features will be NaN-filled at inference time.")

    whisper_model = None
    try:
        whisper_model = transcription.load_whisper_model(config)
    except Exception:
        logger.warning("Whisper unavailable — linguistic/semantic features will be NaN-filled at inference time.")

    st_model = None
    if whisper_model is not None:
        try:
            st_model = semantic_features.load_sentence_transformer(config)
        except Exception:
            logger.warning("sentence-transformers unavailable — semantic features will be NaN-filled at inference time.")

    return InferenceArtifacts(
        model=model, model_name=model_name, preprocessing_pipeline=pipeline,
        feature_names=feature_names, nlp=nlp, whisper_model=whisper_model, sentence_transformer=st_model,
    )


def _compute_features(audio_path: Path, artifacts: InferenceArtifacts, config: dict) -> "tuple[Dict[str, float], Dict[str, bool], str]":
    loaded = preprocessing.load_and_normalize_audio(audio_path, config)
    acoustic = acoustic_features.extract_acoustic_features(loaded.audio, loaded.sample_rate, config)

    transcript = ""
    segments = None
    groups_used = {"acoustic": True, "temporal": True, "linguistic": False, "semantic": False}

    if artifacts.whisper_model is not None:
        result = transcription.transcribe(audio_path, artifacts.whisper_model, config)
        if result.succeeded:
            transcript = result.text
            segments = result.segments

    temporal = temporal_features.extract_temporal_features(loaded.audio, loaded.sample_rate, segments, config)

    if artifacts.nlp is not None:
        linguistic = linguistic_features.extract_linguistic_features(transcript, artifacts.nlp)
        groups_used["linguistic"] = True
    else:
        linguistic = {name: float("nan") for name in linguistic_features.FEATURE_NAMES}

    if artifacts.sentence_transformer is not None:
        semantic = semantic_features.extract_semantic_features(transcript, artifacts.sentence_transformer, config)
        groups_used["semantic"] = True
    else:
        semantic = {name: float("nan") for name in semantic_features.FEATURE_NAMES}

    all_features = {**acoustic, **temporal, **linguistic, **semantic}
    return all_features, groups_used, transcript


def predict_single_recording(audio_path: Path, artifacts: InferenceArtifacts, config: dict) -> PredictionResult:
    """Run the full inference pipeline on one new recording.

    Raises:
        src.data.preprocessing.AudioLoadError: if the audio cannot be
            loaded/validated (propagated, not swallowed — a prediction on
            invalid audio must not be silently produced).
    """
    audio_path = Path(audio_path)
    raw_features, groups_used, transcript = _compute_features(audio_path, artifacts, config)

    import pandas as pd
    feature_row = pd.DataFrame(
        [[raw_features.get(name, np.nan) for name in artifacts.feature_names]],
        columns=artifacts.feature_names,
    )
    X = artifacts.preprocessing_pipeline.transform(feature_row)

    proba = None
    if hasattr(artifacts.model, "predict_proba"):
        proba = float(artifacts.model.predict_proba(X)[0, 1])
        predicted_label = int(proba >= 0.5)
    else:
        predicted_label = int(artifacts.model.predict(X)[0])
        proba = float(predicted_label)

    top_features = None
    try:
        from src.explainability.shap_analysis import compute_shap_values, explain_instance
        if artifacts.model_name in ("xgboost", "lightgbm"):
            explanation = compute_shap_values(artifacts.model, X, config)
            details = explain_instance(explanation, 0, artifacts.feature_names, X, config.get("explainability", {}).get("top_k_features", 10))
            top_features = {item["feature"]: item["shap_value"] for item in details["top_features"]}
    except Exception as exc:
        logger.warning("Could not compute per-prediction SHAP explanation (%s); omitting.", exc)

    return PredictionResult(
        predicted_label=predicted_label,
        predicted_class="dementia_pattern" if predicted_label == 1 else "no_dementia_pattern",
        probability_dementia_pattern=proba,
        model_name=artifacts.model_name,
        feature_groups_used=groups_used,
        top_contributing_features=top_features,
        transcript=transcript,
    )
