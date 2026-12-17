"""
PROCESS-2 / CognoSpeak external-validation adapter — Stage 6.

PROCESS-2 is used STRICTLY as an independent external validation set,
never merged into DementiaNet training/CV data (per explicit project
requirement). This module has NOT been run against real PROCESS-2 files
in this environment — Hugging Face is not reachable from this sandbox's
network allowlist, and the user has not uploaded PROCESS-2 data here. It
is implemented against a documented, assumed schema (see
ASSUMED_MANIFEST_COLUMNS below) and tested only with synthetic data
matching that schema. The exact column names/audio layout of the real
PROCESS-2 release on Hugging Face MUST be verified against the actual
downloaded files before this is trusted — see
docs/process2_integration.md for the exact local verification steps.

Public interface:
    load_process2_manifest(manifest_csv_path, config) -> pandas.DataFrame
        Reads a user-supplied PROCESS-2 manifest CSV (NOT auto-discovered
        from Hugging Face — the user downloads/exports it locally first)
        and validates it against ASSUMED_MANIFEST_COLUMNS.
    validate_process2_manifest(df) -> dict
        Structural validation report (missing columns, missing values,
        non-binary labels, duplicate sample_ids) - raises ValueError only
        for the required columns being absent; other issues are reported,
        not silently fixed.
    run_external_validation(feature_table, model, preprocessing_pipeline, feature_names, config) -> dict
        One-shot evaluation (NOT cross-validation - PROCESS-2 is a fixed
        external test set) of an already-trained model against PROCESS-2
        features extracted through the SAME src.features pipeline used
        for DementiaNet. Reuses src.models.evaluate.evaluate_model() so
        the metric definitions are identical across both datasets.

ASSUMED_MANIFEST_COLUMNS documents the schema this loader expects; adjust
this module (and the constant) once real PROCESS-2 metadata is inspected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.models import evaluate
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# ASSUMPTION, not verified against a real PROCESS-2/CognoSpeak export.
# Adjust once the real file is inspected (see docs/process2_integration.md).
ASSUMED_MANIFEST_COLUMNS = ["sample_id", "participant_id", "label", "relative_path"]


def load_process2_manifest(manifest_csv_path: Path, config: dict) -> pd.DataFrame:
    """Load a user-provided PROCESS-2 manifest CSV.

    Args:
        manifest_csv_path: path to a CSV the user has produced locally
            from their PROCESS-2/Hugging Face download (this function does
            NOT fetch anything from Hugging Face itself).
        config: full project config (accepted for interface consistency;
            reserved for future PROCESS-2-specific settings).

    Raises:
        FileNotFoundError: if manifest_csv_path does not exist.
        ValueError: if any of ASSUMED_MANIFEST_COLUMNS is missing — this
            is the first signal that the real PROCESS-2 export's schema
            differs from what this module assumes, and must be fixed
            here (not worked around silently) before proceeding.
    """
    manifest_csv_path = Path(manifest_csv_path)
    if not manifest_csv_path.is_file():
        raise FileNotFoundError(
            f"PROCESS-2 manifest not found at {manifest_csv_path}. This module "
            "does not download PROCESS-2 itself - export/build a manifest CSV "
            "from your local PROCESS-2 download first. See "
            "docs/process2_integration.md."
        )

    df = pd.read_csv(manifest_csv_path, dtype=str)
    missing = [c for c in ASSUMED_MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"PROCESS-2 manifest at {manifest_csv_path} is missing expected "
            f"column(s) {missing}. This module's ASSUMED_MANIFEST_COLUMNS "
            f"({ASSUMED_MANIFEST_COLUMNS}) has not been verified against a "
            "real PROCESS-2 export - inspect the actual file and update "
            "src/data/process2_loader.py accordingly rather than fabricating "
            "the missing columns."
        )
    df["label"] = df["label"].astype(int)
    logger.info("Loaded PROCESS-2 manifest: %d rows from %s.", len(df), manifest_csv_path)
    return df


def validate_process2_manifest(df: pd.DataFrame) -> Dict[str, Any]:
    """Structural validation report for a loaded PROCESS-2 manifest.
    Never modifies df; only reports.
    """
    report: Dict[str, Any] = {
        "n_rows": len(df),
        "n_unique_participants": int(df["participant_id"].nunique()) if "participant_id" in df else None,
        "missing_values_per_column": {c: int(df[c].isna().sum()) for c in df.columns},
        "non_binary_labels": [],
        "duplicate_sample_ids": [],
    }
    if "label" in df.columns:
        bad_labels = sorted(set(df["label"].dropna().unique()) - {0, 1})
        report["non_binary_labels"] = [int(x) if pd.notna(x) else x for x in bad_labels]
    if "sample_id" in df.columns:
        dupes = df["sample_id"][df["sample_id"].duplicated()].unique().tolist()
        report["duplicate_sample_ids"] = dupes
    return report


def run_external_validation(
    feature_table: pd.DataFrame,
    model: Any,
    preprocessing_pipeline: Any,
    feature_names: list,
    config: dict,
) -> Dict[str, Any]:
    """Evaluate an already-trained DementiaNet model against PROCESS-2
    features, ONE SHOT (no cross-validation, no re-fitting the
    preprocessing pipeline — it must be the SAME fitted pipeline object
    produced during DementiaNet training, applied here via .transform()
    only, exactly like a held-out CV fold).

    Args:
        feature_table: PROCESS-2 samples run through the SAME
            src.features extractors as DementiaNet (via
            src.features.feature_fusion.build_feature_table()).
        model: a trained model from src.models.cross_validation.train_final_models().
        preprocessing_pipeline: the FITTED (on DementiaNet) pipeline from
            train_final_models() - never re-fit on PROCESS-2.
        feature_names: the exact feature name list the model was trained
            on (models/feature_names.json) - used to catch a schema
            mismatch immediately rather than silently misaligning columns.
        config: full project config.

    Returns:
        Dict with "metrics" (from evaluate.evaluate_model) and
        "dataset_source": "PROCESS-2 (external validation)" so results
        are never confused with DementiaNet CV metrics downstream.

    Raises:
        ValueError: if feature_table's columns don't match feature_names
            exactly (column order/identity, not just count).
    """
    from src.features import feature_fusion

    X_raw, actual_feature_names = feature_fusion.get_feature_matrix(feature_table)
    if actual_feature_names != feature_names:
        raise ValueError(
            "PROCESS-2 feature table's columns do not match the trained model's "
            "expected feature_names exactly - refusing to evaluate with a "
            "silently misaligned feature matrix. Re-extract PROCESS-2 features "
            "using the identical src.features pipeline/version used for training."
        )

    X = preprocessing_pipeline.transform(X_raw)
    y = feature_table["label"].astype(int).values

    metrics = evaluate.evaluate_model(model, X, y)
    logger.info(
        "PROCESS-2 external validation: accuracy=%.3f f1=%.3f roc_auc=%s (n=%d)",
        metrics["accuracy"], metrics["f1"], metrics["roc_auc"], metrics["n_samples"],
    )
    return {"metrics": metrics, "dataset_source": "PROCESS-2 (external validation)"}
