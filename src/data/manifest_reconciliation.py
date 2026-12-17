"""
Manifest reconciliation — Stage 4->5 real-data ingestion checkpoint.

Reconciles the raw local-audit manifest (produced by the standalone,
read-only dataset_audit.py script run against the real DementiaNet audio
on the user's machine) with the project's verified dementia metadata CSV,
producing the canonical manifest consumed by src/data/splitting.py and
(eventually) Stage 5 model training.

Public interface:
    normalize_key(name) -> str
    build_canonical_manifest(config) -> (pandas.DataFrame, dict report)
    save_canonical_manifest(df, config) -> Path
    save_reconciliation_report(report, config) -> Path

Design notes:
    - No control-group metadata CSV exists yet (see docs/dataset.md) — the
      dementia_type/birth/death/first_symptoms/gender/ethnicity/datasplit
      columns are left as NaN (never fabricated) for every nodementia/
      nodementia1 row, with metadata_match_status =
      "no_metadata_source_available".
    - A participant with recordings in BOTH nodementia and nodementia1
      already shares one participant_id in the raw manifest (assigned by
      dataset_audit.py's own normalization) — this module does not
      re-derive that; it trusts and preserves participant_id as-is,
      re-deriving only a fresh normalize_key() for join purposes against
      the dementia metadata CSV.
    - Every row in the raw manifest is preserved in the canonical
      manifest — nothing is silently dropped. Any exclusion must be
      explicit and is reported under report["exclusions"].
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

CANONICAL_COLUMNS = [
    "sample_id", "participant_id", "label", "source_group", "original_condition",
    "raw_participant_folder", "relative_path", "filename", "duration_seconds",
    "sample_rate", "channels", "sample_width", "audio_format", "file_size_bytes",
    "sha256", "duplicate_status", "naming_flag", "metadata_match_status",
    "dementia_type", "birth", "death", "first_symptoms", "gender", "ethnicity", "datasplit",
]

_DEMENTIA_METADATA_COLUMNS = ["dementia_type", "birth", "death", "first_symptoms", "gender", "ethnicity", "datasplit"]


def normalize_key(name: str) -> str:
    """Normalize a participant name for metadata-join comparison only —
    never used to rename anything on disk. Lowercases, strips whitespace/
    punctuation, so "Carol Lee", "carol_lee", and "carol-lee" all compare
    equal.
    """
    key = (name or "").strip().lower()
    key = re.sub(r"[\s_\-\.']+", "", key)
    key = re.sub(r"[^a-z0-9]", "", key)
    return key


def build_canonical_manifest(config: dict) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build the canonical manifest by reconciling the raw local-audit
    manifest with the verified dementia metadata CSV.

    Args:
        config: full project config; reads config.dataset.raw_audit_manifest_csv,
            config.dataset.dementia_metadata_csv.

    Returns:
        (canonical_df, report) where canonical_df has exactly
        CANONICAL_COLUMNS and report is a JSON-serializable dict
        summarizing matched/unmatched counts, duplicates, and exclusions.

    Raises:
        FileNotFoundError: if the raw manifest CSV does not exist.
        ValueError: if any participant_id maps to more than one label
            (a label-integrity violation that must be fixed at the source,
            not silently resolved here).
    """
    dataset_cfg = config.get("dataset", {})
    raw_manifest_path = project_root() / dataset_cfg.get("raw_audit_manifest_csv", "data/raw/dataset_manifest_raw.csv")
    dementia_metadata_path = project_root() / dataset_cfg.get("dementia_metadata_csv", "data/raw/dementia_metadata_verified.csv")

    if not Path(raw_manifest_path).is_file():
        raise FileNotFoundError(f"Raw audit manifest not found: {raw_manifest_path}")

    raw_df = pd.read_csv(raw_manifest_path, dtype=str)
    total_recordings_in = len(raw_df)

    label_counts = raw_df.groupby("participant_id")["label"].nunique()
    conflicting = label_counts[label_counts > 1]
    if len(conflicting):
        raise ValueError(
            f"{len(conflicting)} participant_id(s) map to more than one label "
            f"in the raw manifest — this must be fixed at the source: {list(conflicting.index)}"
        )

    dementia_meta_df = pd.read_csv(dementia_metadata_path, dtype=str, encoding="utf-8-sig")
    dementia_meta_df["_key"] = dementia_meta_df["name"].map(normalize_key)
    meta_by_key = dementia_meta_df.set_index("_key").to_dict(orient="index")

    rows = []
    matched_recordings = 0
    unmatched_recordings = 0
    unmatched_participants = set()
    duplicate_sample_ids = []

    for _, r in raw_df.iterrows():
        row: Dict[str, Any] = {
            "sample_id": r["sample_id"],
            "participant_id": r["participant_id"],
            "label": int(r["label"]),
            "source_group": r["source_group"],
            "original_condition": "dementia" if str(r["label"]) == "1" else "no_dementia",
            "raw_participant_folder": r["raw_participant_folder"],
            "relative_path": r["relative_path"],
            "filename": r["filename"],
            "duration_seconds": float(r["duration_seconds"]) if pd.notna(r.get("duration_seconds")) and r.get("duration_seconds") != "" else None,
            "sample_rate": int(float(r["sample_rate"])) if pd.notna(r.get("sample_rate")) and r.get("sample_rate") != "" else None,
            "channels": int(float(r["channels"])) if pd.notna(r.get("channels")) and r.get("channels") != "" else None,
            "sample_width": r.get("sample_width") or None,
            "audio_format": r.get("audio_format") or None,
            "file_size_bytes": int(r["file_size_bytes"]) if pd.notna(r.get("file_size_bytes")) and r.get("file_size_bytes") != "" else None,
            "sha256": r["sha256"],
            "duplicate_status": r["duplicate_status"],
            "naming_flag": r.get("naming_flag") or "",
        }

        if r["source_group"] == "dementia":
            key = normalize_key(r["raw_participant_folder"])
            meta = meta_by_key.get(key)
            if meta is not None:
                row["metadata_match_status"] = "matched"
                for col in _DEMENTIA_METADATA_COLUMNS:
                    row[col] = meta.get(col) or None
                matched_recordings += 1
            else:
                row["metadata_match_status"] = "unmatched_participant_not_in_metadata_csv"
                for col in _DEMENTIA_METADATA_COLUMNS:
                    row[col] = None
                unmatched_participants.add(r["raw_participant_folder"])
                unmatched_recordings += 1
        else:
            row["metadata_match_status"] = "no_metadata_source_available"
            for col in _DEMENTIA_METADATA_COLUMNS:
                row[col] = None

        rows.append(row)

        if str(r["duplicate_status"]).startswith("duplicate_of:"):
            duplicate_sample_ids.append(r["sample_id"])

    canonical_df = pd.DataFrame(rows, columns=CANONICAL_COLUMNS)

    report = {
        "total_recordings": len(canonical_df),
        "total_unique_participants": int(canonical_df["participant_id"].nunique()),
        "dementia_metadata_reconciliation": {
            "matched_recordings": matched_recordings,
            "unmatched_recordings": unmatched_recordings,
            "unmatched_participants": sorted(unmatched_participants),
        },
        "duplicate_recordings": {
            "count": len(duplicate_sample_ids),
            "sample_ids": duplicate_sample_ids,
        },
        "exclusions": {
            "count": 0,
            "reasons": [],
        },
    }

    if len(canonical_df) != total_recordings_in:
        raise AssertionError(
            "Internal error: canonical manifest row count does not match raw manifest "
            f"row count ({len(canonical_df)} vs {total_recordings_in}) — every raw "
            "recording must be preserved."
        )

    logger.info(
        "Built canonical manifest: %d recordings, %d unique participants, "
        "%d dementia-metadata matches, %d unmatched.",
        report["total_recordings"], report["total_unique_participants"],
        matched_recordings, unmatched_recordings,
    )
    return canonical_df, report


def save_canonical_manifest(df: pd.DataFrame, config: dict) -> Path:
    dataset_cfg = config.get("dataset", {})
    out_path = project_root() / dataset_cfg.get("canonical_manifest_csv", "data/processed/canonical_manifest.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved canonical manifest (%d rows) to %s.", len(df), out_path)
    return out_path


def save_reconciliation_report(report: dict, config: dict) -> Path:
    dataset_cfg = config.get("dataset", {})
    out_path = project_root() / dataset_cfg.get("reconciliation_report_json", "data/processed/reconciliation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved reconciliation report to %s.", out_path)
    return out_path
