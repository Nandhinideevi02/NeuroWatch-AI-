"""
Feature fusion — Stage 4 implementation.

Combines acoustic, temporal, linguistic, and semantic feature dicts (one
dict per group per sample) into a single, deterministically-ordered
feature table — one row per sample_id, matching the unified manifest's
experimental unit (src/data/dataset_loader.build_unified_manifest()).

METADATA VS. FEATURE SEPARATION (Section 17 of the master spec — load-
bearing):
    - `sample_id` is retained as row-identifying metadata, NOT a feature.
    - `participant_id` is retained for grouping/leakage-prevention
      (src/data/splitting.py), NOT a feature.
    - `label` is the prediction target, NOT a feature.
    - `original_condition` (dementia subtype) is retained for transparency
      only and is explicitly EXCLUDED from the feature matrix, per
      config.dataset.label_mapping.exclude_original_condition_as_feature.
    build_feature_table() therefore returns a DataFrame whose columns are
    split conceptually into METADATA_COLUMNS + the four feature groups'
    FEATURE_NAMES; get_feature_matrix() below is the one place that
    actually drops metadata to produce the X passed to a model, so there
    is a single, auditable choke point rather than every caller having to
    remember to exclude the same columns correctly.

Public interface:
    build_feature_table(per_sample_features, config) -> pandas.DataFrame
    get_feature_matrix(feature_table) -> (pandas.DataFrame X, list[str] feature_names)
    save_feature_schema(feature_names, config) -> None
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.features import acoustic_features, linguistic_features, semantic_features, temporal_features
from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

# Columns that identify/describe a row but must NEVER be fed to a model as
# an input feature. `label` is included here too — it is the target, kept
# in the same table for convenience, but get_feature_matrix() always drops
# it along with the others.
METADATA_COLUMNS: List[str] = [
    "sample_id",
    "participant_id",
    "label",
    "original_condition",
    "source_group",
]

# Fixed column order for the feature portion of the table, derived from
# each extractor module's own FEATURE_NAMES so a change to one extractor's
# schema automatically propagates here without a second place to edit.
ALL_FEATURE_NAMES: List[str] = (
    list(acoustic_features.FEATURE_NAMES)
    + list(temporal_features.FEATURE_NAMES)
    + list(linguistic_features.FEATURE_NAMES)
    + list(semantic_features.FEATURE_NAMES)
)


def build_feature_table(per_sample_features: List[Dict[str, Any]], config: dict) -> pd.DataFrame:
    """Build the unified feature table from a list of per-sample dicts.

    Args:
        per_sample_features: one dict per sample, each containing:
            - the metadata keys in METADATA_COLUMNS present for that sample
              (sample_id and participant_id are required; label/
              original_condition/source_group are optional and filled with
              None if absent)
            - the flattened union of the four feature-group dicts (i.e.
              each dict's keys already match ALL_FEATURE_NAMES — this
              function does not itself call the extractors, it only
              assembles their already-computed output)
        config: full project config (accepted for interface consistency;
            not currently used directly).

    Returns:
        pandas.DataFrame with columns METADATA_COLUMNS + ALL_FEATURE_NAMES,
        in that fixed order. Any missing feature value for a row is
        recorded as NaN (via pandas' natural missing-key handling) rather
        than silently defaulting to 0, so build_preprocessing_pipeline()'s
        imputer has an honest picture of what is actually missing vs.
        measured as zero.

    Raises:
        ValueError: if `per_sample_features` is empty, or if any row is
            missing sample_id/participant_id (required identity columns —
            a row without them cannot be traced back to a recording/person
            for leakage-safe splitting).
    """
    if not per_sample_features:
        raise ValueError("build_feature_table() received an empty list of samples.")

    rows = []
    for i, sample in enumerate(per_sample_features):
        if "sample_id" not in sample or sample["sample_id"] in (None, ""):
            raise ValueError(f"Sample at index {i} is missing a required 'sample_id'.")
        if "participant_id" not in sample or sample["participant_id"] in (None, ""):
            raise ValueError(
                f"Sample at index {i} (sample_id={sample.get('sample_id')!r}) is "
                "missing a required 'participant_id' — cannot be safely grouped "
                "for leakage-aware splitting without it."
            )

        row: Dict[str, Any] = {}
        for col in METADATA_COLUMNS:
            row[col] = sample.get(col)
        for name in ALL_FEATURE_NAMES:
            value = sample.get(name, np.nan)
            # Replace inf/-inf with NaN here (single choke point) so every
            # downstream consumer sees the same "missing" representation
            # rather than each extractor having to remember to do this.
            if isinstance(value, (int, float)) and not np.isfinite(value):
                value = np.nan
            row[name] = value
        rows.append(row)

    table = pd.DataFrame(rows, columns=METADATA_COLUMNS + ALL_FEATURE_NAMES)

    n_duplicate_ids = table["sample_id"].duplicated().sum()
    if n_duplicate_ids:
        raise ValueError(
            f"build_feature_table() found {n_duplicate_ids} duplicate sample_id "
            "value(s) — every row must correspond to exactly one recording."
        )

    logger.info(
        "Built feature table: %d samples x %d feature columns (+ %d metadata columns).",
        len(table), len(ALL_FEATURE_NAMES), len(METADATA_COLUMNS),
    )
    return table


def get_feature_matrix(feature_table: pd.DataFrame) -> "tuple[pd.DataFrame, List[str]]":
    """Split a feature table into (X, feature_names), dropping every
    metadata column (including `label`) so callers cannot accidentally
    train on sample_id/participant_id/label/original_condition/
    source_group.

    This is the single choke point for that exclusion — prefer this over
    each caller re-deriving which columns to drop.

    Returns:
        X: DataFrame containing only the feature columns, in
            ALL_FEATURE_NAMES order.
        feature_names: the same list, returned alongside X for callers
            that want it without re-deriving it from X.columns.
    """
    missing = [c for c in ALL_FEATURE_NAMES if c not in feature_table.columns]
    if missing:
        raise ValueError(f"feature_table is missing expected feature column(s): {missing}")
    X = feature_table[ALL_FEATURE_NAMES].copy()
    return X, list(ALL_FEATURE_NAMES)


def save_feature_schema(feature_names: List[str], config: dict) -> None:
    """Write models/feature_names.json — the single source of truth for
    column order, so train.py and predict.py can never silently drift out
    of sync on which column index means which feature.
    """
    models_dir = project_root() / config.get("paths", {}).get("models_dir", "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "feature_names.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(list(feature_names), f, indent=2)
    logger.info("Saved feature schema (%d features) to %s.", len(feature_names), out_path)
