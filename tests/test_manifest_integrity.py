"""
Tests for the real canonical dataset manifest (Stage 4->5 ingestion
checkpoint) at data/processed/canonical_manifest.csv.

These tests run against the REAL DementiaNet manifest produced by
scripts/dataset_audit.py from the actual downloaded audio, reconciled
against data/raw/dementia_metadata_verified.csv. They do NOT require the
raw audio itself to be present (the manifest contains only metadata:
paths, hashes, durations - no audio bytes), so these tests run in any
environment that has the committed manifest CSV, including CI.

Covers: participant-level grouping, nodementia/nodementia1 overlap
handling, duplicate handling, label integrity, leakage prevention, and
general manifest schema validation.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import pytest

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "canonical_manifest.csv"

REQUIRED_COLUMNS = {
    "sample_id", "participant_id", "label", "source_group", "original_condition",
    "raw_participant_folder", "relative_path", "filename",
    "duration_seconds", "sample_rate", "channels", "sha256",
    "duplicate_status", "metadata_match_status",
}


@pytest.fixture(scope="module")
def manifest_rows():
    if not MANIFEST_PATH.is_file():
        pytest.skip(
            f"Real canonical manifest not present at {MANIFEST_PATH} in this "
            "environment (it is generated from the real local audio dataset, "
            "not fabricated/checked in as a placeholder)."
        )
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        pytest.skip("Canonical manifest exists but is empty.")
    return rows


# --------------------------------------------------------------------------
# Schema validation
# --------------------------------------------------------------------------

def test_manifest_has_required_columns(manifest_rows):
    columns = set(manifest_rows[0].keys())
    missing = REQUIRED_COLUMNS - columns
    assert not missing, f"Canonical manifest is missing required column(s): {missing}"


def test_every_row_has_sample_id_and_participant_id(manifest_rows):
    for row in manifest_rows:
        assert row["sample_id"], "Found a row with an empty sample_id."
        assert row["participant_id"], "Found a row with an empty participant_id."


def test_sample_ids_are_unique(manifest_rows):
    ids = [r["sample_id"] for r in manifest_rows]
    dupes = [sid for sid, count in Counter(ids).items() if count > 1]
    assert not dupes, f"Duplicate sample_id(s) found in manifest: {dupes}"


def test_labels_are_binary(manifest_rows):
    labels = {r["label"] for r in manifest_rows}
    assert labels <= {"0", "1"}, f"Found non-binary label value(s): {labels}"


# --------------------------------------------------------------------------
# Label integrity
# --------------------------------------------------------------------------

def test_no_participant_has_conflicting_labels(manifest_rows):
    """Every recording belonging to one participant_id must carry the same
    label - a participant cannot be both 'dementia' and 'no-dementia'.
    """
    pid_labels = defaultdict(set)
    for r in manifest_rows:
        pid_labels[r["participant_id"]].add(r["label"])
    conflicts = {pid: labels for pid, labels in pid_labels.items() if len(labels) > 1}
    assert not conflicts, f"participant_id(s) with conflicting labels: {conflicts}"


def test_dementia_and_control_participant_id_namespaces_never_collide(manifest_rows):
    """participant_id values are namespaced (dementia::... / control::...)
    specifically so a control-group person's name can never silently merge
    with a dementia-group person's name into one participant_id. Verify
    that namespacing actually holds across the real manifest.
    """
    for r in manifest_rows:
        if r["label"] == "1":
            assert r["participant_id"].startswith("dementia::"), (
                f"Dementia-labeled row has a non-'dementia::' participant_id: {r['participant_id']}"
            )
        else:
            assert r["participant_id"].startswith("control::"), (
                f"No-dementia-labeled row has a non-'control::' participant_id: {r['participant_id']}"
            )


def test_dementia_metadata_matches_are_internally_consistent(manifest_rows):
    """Every row whose metadata_match_status is 'matched' must have a
    non-empty dementia_type (came from the verified metadata CSV) and
    label == 1 (only dementia-group participants have metadata matches in
    this dataset - there is no control-group metadata source yet).
    """
    for r in manifest_rows:
        if r.get("metadata_match_status") == "matched":
            assert r["label"] == "1", (
                f"Row matched against dementia metadata but label != 1: {r['sample_id']}"
            )
            assert r.get("dementia_type"), (
                f"Row marked 'matched' but has no dementia_type value: {r['sample_id']}"
            )


# --------------------------------------------------------------------------
# nodementia / nodementia1 overlap handling
# --------------------------------------------------------------------------

def test_overlapping_control_participants_share_one_participant_id(manifest_rows):
    """A person appearing in BOTH nodementia and nodementia1 under
    different folder-name spellings/casing must resolve to exactly one
    participant_id - this is the whole point of canonicalization, and the
    real dataset has 28 such participants per the local audit.
    """
    control_rows = [r for r in manifest_rows if r["source_group"] in ("nodementia", "nodementia1")]
    pid_to_groups = defaultdict(set)
    for r in control_rows:
        pid_to_groups[r["participant_id"]].add(r["source_group"])

    overlapping_pids = {pid for pid, groups in pid_to_groups.items() if len(groups) == 2}
    # We know from the real audit report there are exactly 28 overlapping
    # participants. Assert the manifest reflects that, not an arbitrary
    # "at least some overlap" check, so a regression in canonicalization
    # logic would be caught.
    assert len(overlapping_pids) == 28, (
        f"Expected 28 participants present in both nodementia and nodementia1 "
        f"(per the verified local audit), found {len(overlapping_pids)}."
    )


def test_overlapping_participants_recordings_are_all_retained(manifest_rows):
    """For overlapping participants, recordings from BOTH nodementia and
    nodementia1 must be retained as separate samples under the same
    participant_id - never silently dropped as if they were duplicates.
    """
    control_rows = [r for r in manifest_rows if r["source_group"] in ("nodementia", "nodementia1")]
    pid_to_rows = defaultdict(list)
    for r in control_rows:
        pid_to_rows[r["participant_id"]].append(r)

    for pid, rows in pid_to_rows.items():
        groups_present = {r["source_group"] for r in rows}
        if len(groups_present) == 2:
            # This is an overlapping participant - both groups' recordings
            # must appear, and every recording must keep a unique sample_id.
            assert len(rows) >= 2, f"Overlapping participant {pid} has fewer than 2 recordings total."
            sample_ids = {r["sample_id"] for r in rows}
            assert len(sample_ids) == len(rows), f"Overlapping participant {pid} has duplicate sample_ids."


# --------------------------------------------------------------------------
# Duplicate handling
# --------------------------------------------------------------------------

def test_no_undetected_cross_label_duplicate_content(manifest_rows):
    """No two recordings with different labels should share identical
    audio content (SHA-256) - that would indicate the same file was
    mistakenly filed under both a dementia and a no-dementia folder,
    corrupting the label. This is a leakage/label-integrity check, not
    just a storage-efficiency one.
    """
    hash_to_labels = defaultdict(set)
    for r in manifest_rows:
        hash_to_labels[r["sha256"]].add(r["label"])
    cross_label_hashes = {h: labels for h, labels in hash_to_labels.items() if len(labels) > 1}
    assert not cross_label_hashes, (
        f"Found identical audio content assigned to conflicting labels: {cross_label_hashes}"
    )


def test_duplicate_status_values_are_recognized(manifest_rows):
    valid_prefixes = ("unique", "original_of_", "duplicate_of:", "hash_unavailable")
    for r in manifest_rows:
        status = r["duplicate_status"]
        assert any(status.startswith(p) for p in valid_prefixes), (
            f"Unrecognized duplicate_status value: {status!r} for sample_id={r['sample_id']}"
        )


# --------------------------------------------------------------------------
# Leakage prevention (participant-level grouping contract)
# --------------------------------------------------------------------------

def test_manifest_never_uses_label_as_a_grouping_key_by_accident(manifest_rows):
    """Sanity check that participant_id is NOT simply a re-encoding of
    label (which would silently defeat participant-level grouping by
    making every dementia recording "one participant" and vice versa).
    """
    dementia_pids = {r["participant_id"] for r in manifest_rows if r["label"] == "1"}
    control_pids = {r["participant_id"] for r in manifest_rows if r["label"] == "0"}
    assert len(dementia_pids) > 1, "Expected multiple distinct dementia participant_id values."
    assert len(control_pids) > 1, "Expected multiple distinct control participant_id values."


def test_recordings_per_participant_are_grouped_not_split_by_construction(manifest_rows):
    """This does not test an actual train/val/test split (Stage 5 has not
    run), but verifies the manifest itself provides everything
    src/data/splitting.py needs to group by participant_id: every
    participant_id must map to a consistent, non-empty set of sample_ids,
    and no sample_id may appear under more than one participant_id.
    """
    sample_to_pid = {}
    for r in manifest_rows:
        sid = r["sample_id"]
        if sid in sample_to_pid:
            assert sample_to_pid[sid] == r["participant_id"], (
                f"sample_id {sid} is associated with two different participant_id values."
            )
        sample_to_pid[sid] = r["participant_id"]
