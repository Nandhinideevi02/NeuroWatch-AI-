"""
Tests for src/data/dataset_loader.py, src/data/dataset_validator.py, and
src/data/splitting.py.

Uses small, synthetic fixtures (a temp CSV, temp WAV-shaped folders) rather
than the real DementiaNet data, per Section 15 of the master spec ("Tests
should not require the complete dataset").
"""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.data import dataset_loader as dl
from src.data import dataset_validator as dv
from src.data import splitting as sp


@pytest.fixture
def sample_config(tmp_path):
    """A minimal config dict mirroring config/config.yaml's dataset block,
    pointed at temp-directory fixtures instead of real project data.
    Includes enough participants for a 2-fold StratifiedGroupKFold test."""
    dementia_csv = tmp_path / "dementia_metadata_verified.csv"
    dementia_csv.write_text(
        "name,dementia_type,birth,death,first_symptoms,urls_after_symptoms,"
        "urls_5_years,urls_5_10_years,urls_10_15_years,gender,ethnicity,"
        "datasplit,unknown_1,unknown_2,unknown_3\n"
        'Person A,Alzheimer,1930,2010,2005,,https://www.youtube.com/watch?v=aaa1,,,'
        'male,Caucasian/White,train,,,\n'
        'Person B,Dementia,1935,2015,2010,https://youtu.be/bbb1,'
        'https://youtu.be/bbb2;https://youtu.be/bbb3,,,female,Asian,valid,,,\n'
        'Person C,Lewy body,1940,2020,2015,,,,https://www.youtube.com/watch?v=ccc1,'
        'male,Caucasian/White,test,,,\n'
        'Person D,Alzheimer,1945,2019,2012,,https://www.youtube.com/watch?v=ddd1,,,'
        'female,Caucasian/White,train,,,\n',
        encoding="utf-8",
    )

    control_dir = tmp_path / "control_audio"
    for pname, n_clips in [("person-w", 1), ("person-x", 1), ("person-y", 2), ("person-z", 1)]:
        d = control_dir / pname
        d.mkdir(parents=True)
        for i in range(n_clips):
            (d / f"clip{i}.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    config = {
        "project": {"random_seed": 42},
        "paths": {"outputs_reports": str(tmp_path / "outputs" / "reports")},
        "audio": {"min_duration_seconds": 2.0},
        "modeling": {"cv_folds": 2},
        "dataset": {
            "dementia_metadata_csv": str(dementia_csv.relative_to(tmp_path)),
            "known_verified_columns_dementia_tab": [
                "name", "dementia_type", "birth", "death", "first_symptoms",
                "urls_after_symptoms", "urls_5_years", "urls_5_10_years",
                "urls_10_15_years", "gender", "ethnicity", "datasplit",
                "unknown_1", "unknown_2", "unknown_3",
            ],
            "temporal_bucket_columns": {
                "urls_after_symptoms": "after_symptoms",
                "urls_5_years": "0_5_years_before",
                "urls_5_10_years": "5_10_years_before",
                "urls_10_15_years": "10_15_years_before",
            },
            "control_audio_local_dir": str(control_dir.relative_to(tmp_path)),
            "participant_group_key": "participant_id",
            "label_mapping": {
                "positive_class_name": "dementia",
                "negative_class_name": "no_dementia",
                "positive_value": 1,
                "negative_value": 0,
                "exclude_original_condition_as_feature": True,
            },
        },
    }
    return config, tmp_path


@pytest.fixture(autouse=True)
def patch_project_root(monkeypatch, sample_config):
    config, tmp_path = sample_config
    monkeypatch.setattr("src.data.dataset_loader.project_root", lambda: tmp_path)
    monkeypatch.setattr("src.data.dataset_validator.project_root", lambda: tmp_path)
    yield


def _build_manifest(config):
    dem_df = dl.load_dementia_metadata(config)
    ctrl_df = dl.load_control_metadata(config)
    return dl.build_unified_manifest(dem_df, ctrl_df, config)


def test_load_dementia_metadata_reshapes_to_long_format(sample_config):
    config, _ = sample_config
    df = dl.load_dementia_metadata(config)
    # A:1, B:1+2=3, C:1, D:1 -> 6 total rows
    assert len(df) == 6
    assert set(df["speaker_id"]) == {"person-a", "person-b", "person-c", "person-d"}
    assert (df["participant_id_status"] == "verified").all()
    assert (df["assumed_participant_id"] == False).all()  # noqa: E712


def test_load_dementia_metadata_rejects_schema_drift(sample_config):
    config, _ = sample_config
    bad_config = copy.deepcopy(config)
    bad_config["dataset"]["known_verified_columns_dementia_tab"] = ["wrong", "columns"]
    with pytest.raises(ValueError, match="do not match the verified schema"):
        dl.load_dementia_metadata(bad_config)


def test_load_control_metadata_flags_assumed_ids(sample_config):
    config, _ = sample_config
    df = dl.load_control_metadata(config)
    assert len(df) == 5  # w:1, x:1, y:2, z:1
    assert (df["participant_id_status"] == "assumed").all()
    assert (df["assumed_participant_id"] == True).all()  # noqa: E712
    assert set(df["participant_id"]) == {"person-w", "person-x", "person-y", "person-z"}


def test_load_control_metadata_missing_dir_returns_empty(sample_config):
    config, _ = sample_config
    config["dataset"]["control_audio_local_dir"] = "does_not_exist"
    df = dl.load_control_metadata(config)
    assert len(df) == 0
    assert "participant_id_status" in df.columns


def test_build_unified_manifest_schema_and_labels(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)

    for col in dv.REQUIRED_MANIFEST_COLUMNS:
        assert col in manifest.columns

    assert set(manifest.loc[manifest["source_group"] == "dementia", "label"]) == {1}
    assert set(manifest.loc[manifest["source_group"] == "control", "label"]) == {0}
    assert manifest["sample_id"].is_unique
    # Control rows must use the explicit UNAVAILABLE sentinel, not blank/None
    assert (manifest.loc[manifest["source_group"] == "control", "datasplit"] == dl.UNAVAILABLE).all()
    assert (manifest.loc[manifest["source_group"] == "control", "temporal_bucket"] == dl.UNAVAILABLE).all()


def test_validator_classifies_facts_explicitly(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)
    report = dv.run_full_validation(manifest, config, save_report=False)

    fc = report.fact_classification
    assert fc["dementia_group_participant_identity"] == dv.STATUS_VERIFIED
    assert fc["control_group_participant_identity"] == dv.STATUS_ASSUMED
    assert fc["control_group_sheet_schema"] == dv.STATUS_UNAVAILABLE
    assert fc["n_dementia_participants_current_run"] == 4
    assert fc["n_control_participants_current_run"] == 4


def test_validator_detects_no_leakage_in_clean_manifest(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)
    report = dv.run_full_validation(manifest, config, save_report=True)
    assert report.schema_ok
    assert report.leakage_audit["leakage_detected"] is False
    ctrl_rows = manifest[manifest["source_group"] == "control"]
    assert report.leakage_audit["unsplit_row_count"] == len(ctrl_rows)


def test_validator_detects_injected_leakage(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)

    leaking_row = manifest[manifest["participant_id"] == "Person A"].iloc[[0]].copy()
    leaking_row["datasplit"] = "valid"
    leaking_row["sample_id"] = "dem__person-a__leak__999"
    manifest = pd.concat([manifest, leaking_row], ignore_index=True)

    report = dv.run_full_validation(manifest, config, save_report=False)
    assert report.leakage_audit["leakage_detected"] is True
    assert "Person A" in report.leakage_audit["pairwise_participant_intersections"]["train_vs_valid"]


def test_validator_flags_duplicate_sample_ids(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)

    dup_row = manifest.iloc[[0]].copy()
    manifest = pd.concat([manifest, dup_row], ignore_index=True)

    report = dv.run_full_validation(manifest, config, save_report=False)
    assert report.duplicate_sample_ids == 1
    assert any("duplicate sample_id" in w.lower() for w in report.warnings)


def test_validator_detects_empty_and_invalid_audio_files(sample_config, tmp_path):
    config, _ = sample_config
    manifest = _build_manifest(config)

    # Corrupt one real control audio file (invalid header) and empty another
    ctrl_rows = manifest[manifest["source_group"] == "control"]
    path_to_corrupt = ctrl_rows.iloc[0]["audio_path"]
    path_to_empty = ctrl_rows.iloc[1]["audio_path"]
    with open(path_to_corrupt, "wb") as f:
        f.write(b"NOT A WAV FILE")
    with open(path_to_empty, "wb") as f:
        f.write(b"")

    report = dv.run_full_validation(manifest, config, save_report=False)
    assert report.invalid_wav_files >= 1
    assert report.empty_files >= 1


def test_validator_detects_duplicate_audio_content(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)

    ctrl_rows = manifest[manifest["source_group"] == "control"]
    src_path = ctrl_rows.iloc[0]["audio_path"]
    dup_path = src_path.replace(".wav", "_copy.wav")
    with open(src_path, "rb") as fsrc, open(dup_path, "wb") as fdst:
        fdst.write(fsrc.read())

    dup_row = ctrl_rows.iloc[[0]].copy()
    dup_row["audio_path"] = dup_path
    dup_row["sample_id"] = "ctrl__extra_copy__999"
    manifest = pd.concat([manifest, dup_row], ignore_index=True)

    report = dv.run_full_validation(manifest, config, save_report=False)
    assert report.duplicate_audio_content_hashes >= 1


def test_assign_cv_folds_no_leakage(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)

    manifest_with_folds = sp.assign_cv_folds(manifest, config)
    assert "cv_fold" in manifest_with_folds.columns
    assert (manifest_with_folds["cv_fold"] >= 0).all()

    leakage = dv.check_cv_fold_leakage(manifest_with_folds, group_key="participant_id")
    assert leakage["checked"] is True
    assert leakage["leakage_detected"] is False

    summary = sp.summarize_folds(manifest_with_folds)
    assert summary["n_participants"].sum() == manifest["participant_id"].nunique()


def test_assign_cv_folds_rejects_inconsistent_labels(sample_config):
    config, _ = sample_config
    manifest = _build_manifest(config)

    # Inject a data error: same participant_id, contradictory label
    bad_row = manifest.iloc[[0]].copy()
    bad_row["label"] = 1 - bad_row["label"]
    manifest = pd.concat([manifest, bad_row], ignore_index=True)

    with pytest.raises(ValueError, match="more than one"):
        sp.assign_cv_folds(manifest, config)
