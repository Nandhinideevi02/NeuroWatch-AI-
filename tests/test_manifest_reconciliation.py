"""
Tests for src/data/manifest_reconciliation.py (Stage 4->5 checkpoint).

Uses small, hand-built synthetic raw-audit-manifest and metadata CSVs
written to tmp_path — NOT the real 455-row DementiaNet audit output. The
real manifest is validated separately by tests/test_manifest_integrity.py,
which reads data/processed/canonical_manifest.csv directly and asserts
structural invariants only (never a hardcoded participant/subtype
distribution).
"""

from __future__ import annotations

import csv
import json

import pandas as pd
import pytest

from src.data import manifest_reconciliation as mr

RAW_MANIFEST_FIELDS = [
    "sample_id", "participant_id", "raw_participant_folder", "label", "source_group",
    "source_folder", "relative_path", "filename", "file_size_bytes", "duration_seconds",
    "sample_rate", "channels", "sample_width", "audio_format", "sha256",
    "metadata_status", "duplicate_status", "naming_flag", "metadata_match_status",
]


def _raw_row(sample_id, participant_id, raw_folder, label, source_group, sha256="abc123", duplicate_status="unique"):
    return {
        "sample_id": sample_id,
        "participant_id": participant_id,
        "raw_participant_folder": raw_folder,
        "label": label,
        "source_group": source_group,
        "source_folder": f"/fake/{source_group}",
        "relative_path": f"{source_group}/{raw_folder}/{sample_id}.wav",
        "filename": f"{sample_id}.wav",
        "file_size_bytes": 123456,
        "duration_seconds": 10.0,
        "sample_rate": 16000,
        "channels": 1,
        "sample_width": 16,
        "audio_format": "WAV",
        "sha256": sha256,
        "metadata_status": "ok",
        "duplicate_status": duplicate_status,
        "naming_flag": "",
        "metadata_match_status": "metadata_csv_not_provided",
    }


def _write_raw_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_MANIFEST_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _write_dementia_metadata(path, people):
    fieldnames = ["name", "dementia_type", "birth", "death", "first_symptoms", "gender", "ethnicity", "datasplit"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in people:
            row = {k: "" for k in fieldnames}
            row.update(p)
            writer.writerow(row)


@pytest.fixture
def synthetic_setup(tmp_path, monkeypatch):
    raw_manifest_path = tmp_path / "raw_manifest.csv"
    metadata_path = tmp_path / "metadata.csv"

    _write_dementia_metadata(metadata_path, [
        {"name": "Jane Doe", "dementia_type": "Alzheimer", "gender": "female", "datasplit": "train"},
        {"name": "John Roe", "dementia_type": "Lewy body", "gender": "male", "datasplit": "valid"},
    ])

    rows = [
        _raw_row("s1", "dementia::janedoe", "Jane Doe", 1, "dementia"),
        _raw_row("s2", "dementia::johnroe", "John  Roe", 1, "dementia"),  # extra space, still matches
        _raw_row("s3", "dementia::unknown", "Unknown Person", 1, "dementia"),  # no metadata match
        _raw_row("s4", "control::carollee", "Carol Lee", 0, "nodementia", sha256="dup", duplicate_status="original_of_1_duplicate(s)"),
        _raw_row("s5", "control::carollee", "carol_lee", 0, "nodementia1", sha256="dup", duplicate_status="duplicate_of:s4"),
        _raw_row("s6", "control::davekim", "Dave Kim", 0, "nodementia"),
    ]
    _write_raw_manifest(raw_manifest_path, rows)

    monkeypatch.setattr(mr, "project_root", lambda: tmp_path)
    config = {
        "dataset": {
            "raw_audit_manifest_csv": str(raw_manifest_path),
            "dementia_metadata_csv": str(metadata_path),
            "canonical_manifest_csv": str(tmp_path / "canonical.csv"),
            "reconciliation_report_json": str(tmp_path / "report.json"),
        }
    }
    return config, tmp_path


def test_basic_shape_and_columns(synthetic_setup):
    config, _ = synthetic_setup
    df, report = mr.build_canonical_manifest(config)
    assert len(df) == 6
    assert list(df.columns) == mr.CANONICAL_COLUMNS


def test_dementia_metadata_matching(synthetic_setup):
    config, _ = synthetic_setup
    df, report = mr.build_canonical_manifest(config)

    jane = df[df["participant_id"] == "dementia::janedoe"].iloc[0]
    assert jane["metadata_match_status"] == "matched"
    assert jane["dementia_type"] == "Alzheimer"

    # "John  Roe" (double space) still normalizes to match "John Roe".
    john = df[df["participant_id"] == "dementia::johnroe"].iloc[0]
    assert john["metadata_match_status"] == "matched"
    assert john["dementia_type"] == "Lewy body"

    unknown = df[df["participant_id"] == "dementia::unknown"].iloc[0]
    assert unknown["metadata_match_status"] == "unmatched_participant_not_in_metadata_csv"
    assert pd.isna(unknown["dementia_type"])

    assert report["dementia_metadata_reconciliation"]["matched_recordings"] == 2
    assert report["dementia_metadata_reconciliation"]["unmatched_recordings"] == 1
    assert report["dementia_metadata_reconciliation"]["unmatched_participants"] == ["Unknown Person"]


def test_control_group_metadata_never_fabricated(synthetic_setup):
    config, _ = synthetic_setup
    df, report = mr.build_canonical_manifest(config)
    control_rows = df[df["source_group"] != "dementia"]
    assert (control_rows["metadata_match_status"] == "no_metadata_source_available").all()
    for col in ["dementia_type", "birth", "death", "gender", "ethnicity", "datasplit"]:
        assert control_rows[col].isna().all()
    assert (control_rows["original_condition"] == "no_dementia").all()


def test_overlap_participant_unified_and_all_recordings_kept(synthetic_setup):
    config, _ = synthetic_setup
    df, report = mr.build_canonical_manifest(config)
    carol_rows = df[df["participant_id"] == "control::carollee"]
    assert len(carol_rows) == 2  # s4 AND s5, never merged/dropped
    assert set(carol_rows["source_group"]) == {"nodementia", "nodementia1"}


def test_duplicate_recordings_reported_but_never_removed(synthetic_setup):
    config, _ = synthetic_setup
    df, report = mr.build_canonical_manifest(config)
    assert "s5" in df["sample_id"].values  # the duplicate is still present
    assert report["duplicate_recordings"]["count"] == 1
    assert report["duplicate_recordings"]["sample_ids"] == ["s5"]


def test_no_recordings_silently_dropped(synthetic_setup):
    config, tmp_path = synthetic_setup
    df, report = mr.build_canonical_manifest(config)
    raw_df = pd.read_csv(tmp_path / "raw_manifest.csv", dtype=str)
    assert len(df) == len(raw_df)
    assert report["exclusions"]["count"] == 0


def test_conflicting_label_for_same_participant_raises(synthetic_setup, tmp_path):
    config, _ = synthetic_setup
    bad_rows = [
        _raw_row("x1", "dementia::conflict", "Conflict Person", 1, "dementia"),
        _raw_row("x2", "dementia::conflict", "Conflict Person", 0, "dementia"),
    ]
    bad_path = tmp_path / "bad_manifest.csv"
    _write_raw_manifest(bad_path, bad_rows)
    config["dataset"]["raw_audit_manifest_csv"] = str(bad_path)
    with pytest.raises(ValueError, match="more than one label"):
        mr.build_canonical_manifest(config)


def test_missing_raw_manifest_raises(synthetic_setup, tmp_path):
    config, _ = synthetic_setup
    config["dataset"]["raw_audit_manifest_csv"] = str(tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        mr.build_canonical_manifest(config)


def test_save_canonical_manifest_and_report(synthetic_setup):
    config, _ = synthetic_setup
    df, report = mr.build_canonical_manifest(config)
    out_path = mr.save_canonical_manifest(df, config)
    report_path = mr.save_reconciliation_report(report, config)
    assert out_path.is_file()
    assert report_path.is_file()
    reloaded = pd.read_csv(out_path)
    assert len(reloaded) == len(df)
    reloaded_report = json.loads(report_path.read_text())
    assert reloaded_report["total_recordings"] == report["total_recordings"]


class TestNormalizeKey:
    def test_matches_across_case_spacing_punctuation(self):
        assert mr.normalize_key("Carol Lee") == mr.normalize_key("carol_lee")
        assert mr.normalize_key("Al Pacino") == mr.normalize_key("al-pacino")
        assert mr.normalize_key("O'Brien") == mr.normalize_key("obrien")

    def test_distinguishes_different_names(self):
        assert mr.normalize_key("Jane Doe") != mr.normalize_key("John Doe")


# --------------------------------------------------------------------------
# Structural checks against the REAL ingested audit data, if present.
# Structural invariants only - never a hardcoded distribution, so these
# remain valid if the dataset audit is legitimately re-run with more audio.
# --------------------------------------------------------------------------

from src.utils.path_utils import project_root as _real_project_root  # noqa: E402


def _real_data_available():
    return (_real_project_root() / "data" / "raw" / "dataset_manifest_raw.csv").is_file()


@pytest.mark.skipif(not _real_data_available(), reason="Real audit manifest not present in this environment.")
class TestRealIngestedData:
    def _build(self):
        import yaml
        with open(_real_project_root() / "config" / "config.yaml") as f:
            config = yaml.safe_load(f)
        return mr.build_canonical_manifest(config)

    def test_counts_internally_consistent(self):
        df, report = self._build()
        assert len(df) == report["total_recordings"]
        assert df["participant_id"].nunique() == report["total_unique_participants"]
        assert len(df) == df["sample_id"].nunique()

    def test_no_label_conflicts(self):
        df, report = self._build()
        assert (df.groupby("participant_id")["label"].nunique() == 1).all()

    def test_control_group_provenance_never_fabricated(self):
        df, report = self._build()
        control_rows = df[df["source_group"] != "dementia"]
        assert control_rows["dementia_type"].isna().all()
        assert (control_rows["metadata_match_status"] == "no_metadata_source_available").all()
