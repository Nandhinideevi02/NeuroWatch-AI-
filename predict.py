"""
NeuroWatch AI — inference entry point.

PENDING IMPLEMENTATION (Stage 7). Scaffolded now with the intended CLI
surface and pipeline order (Section 25 of the master spec):

    Audio -> validation -> preprocessing -> Whisper -> transcript ->
    feature extraction -> feature ordering (models/feature_names.json) ->
    saved preprocessing pipeline -> saved XGBoost model -> prediction ->
    SHAP -> structured result

The structured result this module will return (once implemented) is a dict
with: transcript, predicted_label, class_probability, feature_values,
top_shap_features, explanation_text, model_info, and the disclaimer string
from src.utils.config_loader.get_disclaimer(). Both app.py (Streamlit) and
src/utils/report_generator.py will consume this same structure so the UI
and the PDF report never diverge.

Usage (once implemented):
    python predict.py --audio path/to/file.wav
"""

from __future__ import annotations

import argparse
import sys

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NeuroWatch AI inference on one audio file.")
    parser.add_argument("--audio", type=str, required=True, help="Path to an audio file.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to the configuration file (default: config/config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("NeuroWatch AI inference entry point invoked (audio=%s).", args.audio)
    logger.error(
        "Inference pipeline is not yet implemented (pending Stage 3-7: no "
        "trained model artifacts exist yet). Refusing to proceed rather than "
        "fabricate a prediction."
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
