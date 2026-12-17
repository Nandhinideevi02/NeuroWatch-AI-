"""
Stage 6: CLI for running NeuroWatch AI inference on one local WAV file.

THIS IS A RESEARCH SCREENING PROTOTYPE, NOT A DIAGNOSTIC TOOL. See the
disclaimer printed with every prediction.

Usage:
    python scripts/predict_single_file.py --audio path/to/recording.wav
    python scripts/predict_single_file.py --audio path/to/recording.wav --model lightgbm

Requires Stage 5 training to have been run first (produces
models/{model}_final.joblib, models/preprocessing_pipeline.joblib,
models/feature_names.json — see scripts/run_stage5_training.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import predict  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", required=True, help="Path to a WAV (or other librosa-readable) audio file.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--model", default=None, help="Which trained model to use (xgboost/lightgbm/logistic_regression). Default: config.modeling.inference_model.")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.model:
        config.setdefault("modeling", {})["inference_model"] = args.model

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        print(f"ERROR: audio file not found: {audio_path}")
        return 1

    try:
        artifacts = predict.load_inference_artifacts(config)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        result = predict.predict_single_recording(audio_path, artifacts, config)
    except Exception as exc:
        print(f"ERROR: inference failed for {audio_path}: {exc}")
        return 1

    print("=" * 70)
    print("NeuroWatch AI — Research Screening Prototype")
    print("=" * 70)
    print(f"File:                 {audio_path}")
    print(f"Model used:           {result.model_name}")
    print(f"Feature groups used:  {result.feature_groups_used}")
    print(f"Predicted class:      {result.predicted_class}")
    print(f"P(dementia-pattern):  {result.probability_dementia_pattern:.3f}")
    if result.top_contributing_features:
        print("\nTop contributing features (SHAP, this prediction only):")
        for name, value in result.top_contributing_features.items():
            print(f"  {name}: {value:+.4f}")
    print("\n" + result.disclaimer)
    print("=" * 70)

    print(json.dumps({
        "predicted_class": result.predicted_class,
        "probability_dementia_pattern": result.probability_dementia_pattern,
        "model_name": result.model_name,
        "feature_groups_used": result.feature_groups_used,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
