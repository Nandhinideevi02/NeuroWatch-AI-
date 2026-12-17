"""
NeuroWatch AI — training entry point.

PENDING IMPLEMENTATION (Stage 5+). This file is scaffolded now with the
intended CLI surface so that the eventual implementation slots in without
restructuring the project, but it does not run a real training pipeline yet
because src/data/dataset_loader.py, src/features/*, and src/models/* are
themselves pending Stage 3/4/5 implementation.

Intended behavior once implemented:
    1. Load config via src.utils.config_loader.get_config()
    2. Load + validate the DementiaNet metadata (src.data.dataset_loader,
       src.data.dataset_validator)
    3. Run the full feature pipeline (src.speech.transcription,
       src.features.*) and cache to data/processed/
    4. Build the leakage-safe, participant-grouped train/valid/test split
    5. Fit the preprocessing pipeline on the training fold only
    6. Train XGBoost and LightGBM (src.models.train_xgboost/train_lightgbm)
    7. Evaluate both (src.models.evaluate) and save metrics/figures
    8. Save all model artifacts to models/ (Section 24)

Usage (once implemented):
    python train.py --config config/config.yaml
"""

from __future__ import annotations

import argparse
import sys

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NeuroWatch AI models.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to the configuration file (default: config/config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("NeuroWatch AI training entry point invoked (config=%s).", args.config)
    logger.error(
        "Training pipeline is not yet implemented (pending Stage 3/4/5: "
        "dataset loader, feature extraction, and model training modules are "
        "currently interface stubs). Refusing to proceed rather than run a "
        "fake or partial pipeline."
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
