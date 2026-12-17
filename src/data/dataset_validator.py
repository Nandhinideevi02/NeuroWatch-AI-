"""
Dataset validation — Stage 3 implementation (audited/corrected).

Validates the unified manifest (from src.data.dataset_loader) for schema
correctness, label sanity, duplicates, audio-file quality, and — critically
— participant-level leakage across evaluation partitions, BEFORE any audio
download or feature extraction happens. Findings are written to
outputs/reports/ as both JSON (machine-readable) and Markdown
(human-readable).

Stage 3 audit correction: every finding is now explicitly classified as one
of VERIFIED / ASSUMED / UNAVAILABLE / PROVISIONAL (see STATUS_* constants
below) rather than left implicit, per the audit's explicit requirement.

Nothing here silently discards rows: every check either passes, or is
recorded as a finding in the returned report.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root

logger = get_logger(__name__)

REQUIRED_MANIFEST_COLUMNS = [
    "sample_id", "participant_id", "speaker_id", "participant_id_status",
    "audio_path", "label", "original_condition", "source_group",
    "datasplit", "temporal_bucket", "language", "duration",
    "assumed_participant_id",
]

# Explicit status vocabulary required by the Stage 3 audit — used to
# classify manifest-level facts, not just individual field values.
STATUS_VERIFIED = "VERIFIED"
STATUS_ASSUMED = "ASSUMED"
STATUS_UNAVAILABLE = "UNAVAILABLE"
STATUS_PROVISIONAL = "PROVISIONAL"

_WAV_MAGIC = b"RIFF"


@dataclass
class ValidationReport:
    generated_at: str
    n_rows: int
    schema_ok: bool
    schema_issues: list[str] = field(default_factory=list)

    label_distribution: dict = field(default_factory=dict)
    source_group_distribution: dict = field(default_factory=dict)
    datasplit_distribution: dict = field(default_factory=dict)
    participant_id_status_distribution: dict = field(default_factory=dict)

    missing_labels: int = 0
    missing_participant_id: int = 0
    duplicate_sample_ids: int = 0
    duplicate_audio_paths: int = 0
    duplicate_audio_content_hashes: int = 0

    missing_audio_files: int = 0
    zero_duration_audio: int = 0
    extremely_short_audio: int = 0
    empty_files: int = 0
    invalid_wav_files: int = 0

    class_imbalance_ratio: float | None = None

    recordings_per_participant: dict = field(default_factory=dict)  # min/max/mean

    leakage_audit: dict = field(default_factory=dict)

    # Stage 3 audit requirement: explicit fact classification, separate
    # from the numeric fields above.
    fact_classification: dict = field(default_factory=dict)

    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def validate_schema(manifest: pd.DataFrame) -> tuple[bool, list[str]]:
    """Check that all required manifest columns are present."""
    issues = []
    for col in REQUIRED_MANIFEST_COLUMNS:
        if col not in manifest.columns:
            issues.append(f"Missing required manifest column: '{col}'")
    return (len(issues) == 0), issues


def validate_labels(manifest: pd.DataFrame) -> tuple[dict, int]:
    """Return the actual observed label distribution and count of missing labels."""
    missing = int(manifest["label"].isna().sum())
    distribution = manifest["label"].value_counts(dropna=True).to_dict()
    distribution = {str(k): int(v) for k, v in distribution.items()}
    return distribution, missing


def _sha256_of_file(path: Path, block_size: int = 65536) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(block_size), b""):
                h.update(block)
        return h.hexdigest()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not hash %s: %s", path, exc)
        return None


def _is_valid_wav_header(path: Path) -> bool:
    """Cheap validity check: does the file start with the RIFF/WAVE magic
    bytes? This catches obviously-corrupt or non-audio files without doing
    a full decode (a full decode happens later in the real Stage 4 audio
    preprocessing pipeline)."""
    try:
        with open(path, "rb") as f:
            header = f.read(12)
        return header[:4] == _WAV_MAGIC and header[8:12] == b"WAVE"
    except Exception:  # noqa: BLE001
        return False


def validate_audio_files(manifest: pd.DataFrame, min_duration_seconds: float) -> dict:
    """
    Check audio files that ARE already resolved (audio_path not None) for
    existence, minimum duration, empty-file, and basic WAV-header validity.
    Also computes content hashes to detect byte-identical duplicate
    recordings (distinct from duplicate *paths*, which is a simpler check
    done separately in run_full_validation).

    Rows with audio_path=None (e.g. not-yet-downloaded dementia-group
    YouTube clips) are counted separately, not treated as errors.
    """
    resolved = manifest[manifest["audio_path"].notna()]
    pending = manifest[manifest["audio_path"].isna()]

    missing_files = 0
    zero_duration = 0
    too_short = 0
    empty_files = 0
    invalid_wav = 0
    hashes: dict[str, list[str]] = {}

    for _, row in resolved.iterrows():
        path = Path(row["audio_path"])
        if not path.is_file():
            missing_files += 1
            continue

        size = path.stat().st_size
        if size == 0:
            empty_files += 1
            continue  # nothing more to check on an empty file

        if path.suffix.lower() == ".wav" and not _is_valid_wav_header(path):
            invalid_wav += 1

        duration = row.get("duration")
        if duration is not None:
            if duration == 0:
                zero_duration += 1
            elif duration < min_duration_seconds:
                too_short += 1

        digest = _sha256_of_file(path)
        if digest:
            hashes.setdefault(digest, []).append(row["sample_id"])

    duplicate_content_groups = {h: ids for h, ids in hashes.items() if len(ids) > 1}
    n_duplicate_content = sum(len(ids) - 1 for ids in duplicate_content_groups.values())

    return {
        "n_resolved": int(len(resolved)),
        "n_pending_download": int(len(pending)),
        "missing_files": missing_files,
        "zero_duration": zero_duration,
        "extremely_short": too_short,
        "empty_files": empty_files,
        "invalid_wav_files": invalid_wav,
        "duplicate_content_hash_groups": duplicate_content_groups,
        "n_duplicate_content_hashes": n_duplicate_content,
    }


def check_participant_level_split(
    manifest: pd.DataFrame, group_key: str = "participant_id", split_column: str = "datasplit"
) -> dict:
    """
    Leakage audit: verify that no participant (grouped by `group_key`)
    appears in more than one of train/valid/test/etc. in `split_column`.

    Rows whose split_column value is the UNAVAILABLE sentinel (or actually
    null) are excluded from the pairwise-intersection check and reported
    separately, since they don't participate in any provided partition.

    NOTE (Stage 3 audit): this checks the *provided* `datasplit` column,
    which is descriptive provenance only as of the audit (see
    src/data/splitting.py). The actual evaluation partitions used for
    modeling come from `cv_fold` (StratifiedGroupKFold), which is checked
    separately via check_cv_fold_leakage() once folds have been assigned.
    """
    from src.data.dataset_loader import UNAVAILABLE

    has_split = manifest[manifest[split_column].notna() & (manifest[split_column] != UNAVAILABLE)]
    unsplit = manifest[manifest[split_column].isna() | (manifest[split_column] == UNAVAILABLE)]

    split_to_participants: dict[str, set] = {}
    for split_name, group in has_split.groupby(split_column):
        split_to_participants[str(split_name)] = set(group[group_key].unique())

    participant_counts = {k: len(v) for k, v in split_to_participants.items()}

    intersections = {}
    split_names = list(split_to_participants.keys())
    leakage_found = False
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap = split_to_participants[a] & split_to_participants[b]
            if overlap:
                leakage_found = True
            intersections[f"{a}_vs_{b}"] = sorted(overlap)

    return {
        "group_key": group_key,
        "participant_counts_by_split": participant_counts,
        "unsplit_row_count": int(len(unsplit)),
        "unsplit_participant_count": int(unsplit[group_key].nunique()) if len(unsplit) else 0,
        "pairwise_participant_intersections": intersections,
        "leakage_detected": leakage_found,
    }


def check_cv_fold_leakage(manifest_with_folds: pd.DataFrame, group_key: str = "participant_id") -> dict:
    """
    Leakage audit for the StratifiedGroupKFold assignment (src.data.splitting).
    Verifies no participant appears in more than one cv_fold.
    """
    if "cv_fold" not in manifest_with_folds.columns:
        return {"checked": False, "reason": "cv_fold column not present (folds not yet assigned)."}

    fold_to_participants = {
        int(fold): set(group[group_key].unique())
        for fold, group in manifest_with_folds.groupby("cv_fold")
    }
    folds = sorted(fold_to_participants.keys())
    intersections = {}
    leakage_found = False
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            a, b = folds[i], folds[j]
            overlap = fold_to_participants[a] & fold_to_participants[b]
            if overlap:
                leakage_found = True
            intersections[f"fold{a}_vs_fold{b}"] = sorted(overlap)

    return {
        "checked": True,
        "group_key": group_key,
        "participant_counts_by_fold": {k: len(v) for k, v in fold_to_participants.items()},
        "pairwise_fold_intersections": intersections,
        "leakage_detected": leakage_found,
    }


def run_full_validation(
    manifest: pd.DataFrame,
    config: dict,
    save_report: bool = True,
) -> ValidationReport:
    """
    Run the complete Stage 3 validation suite against a unified manifest and
    return a ValidationReport. If save_report=True, also writes JSON and
    Markdown copies under outputs/reports/.
    """
    schema_ok, schema_issues = validate_schema(manifest)

    report = ValidationReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        n_rows=len(manifest),
        schema_ok=schema_ok,
        schema_issues=schema_issues,
    )

    if not schema_ok:
        logger.error("Manifest schema validation FAILED: %s", schema_issues)
        if save_report:
            _save_report(report, config)
        return report

    label_dist, missing_labels = validate_labels(manifest)
    report.label_distribution = label_dist
    report.missing_labels = missing_labels

    if len(label_dist) == 2:
        counts = sorted(label_dist.values())
        report.class_imbalance_ratio = round(counts[1] / counts[0], 3) if counts[0] else None

    report.source_group_distribution = {
        str(k): int(v) for k, v in manifest["source_group"].value_counts().to_dict().items()
    }
    report.datasplit_distribution = {
        str(k): int(v) for k, v in manifest["datasplit"].value_counts(dropna=False).to_dict().items()
    }
    report.participant_id_status_distribution = {
        str(k): int(v) for k, v in manifest["participant_id_status"].value_counts(dropna=False).to_dict().items()
    }

    report.missing_participant_id = int(manifest["participant_id"].isna().sum())
    report.duplicate_sample_ids = int(manifest["sample_id"].duplicated().sum())

    audio_paths_present = manifest["audio_path"].dropna()
    report.duplicate_audio_paths = int(audio_paths_present.duplicated().sum())

    min_duration = config.get("audio", {}).get("min_duration_seconds", 2.0)
    audio_report = validate_audio_files(manifest, min_duration)
    report.missing_audio_files = audio_report["missing_files"]
    report.zero_duration_audio = audio_report["zero_duration"]
    report.extremely_short_audio = audio_report["extremely_short"]
    report.empty_files = audio_report["empty_files"]
    report.invalid_wav_files = audio_report["invalid_wav_files"]
    report.duplicate_audio_content_hashes = audio_report["n_duplicate_content_hashes"]

    per_participant_counts = manifest.groupby("participant_id").size()
    report.recordings_per_participant = {
        "min": int(per_participant_counts.min()) if len(per_participant_counts) else 0,
        "max": int(per_participant_counts.max()) if len(per_participant_counts) else 0,
        "mean": round(float(per_participant_counts.mean()), 2) if len(per_participant_counts) else 0.0,
    }

    report.leakage_audit = check_participant_level_split(manifest, group_key="participant_id")

    # ------------------------------------------------------------------
    # Stage 3 audit requirement: explicit VERIFIED/ASSUMED/UNAVAILABLE/
    # PROVISIONAL classification of the key dataset facts.
    # ------------------------------------------------------------------
    report.fact_classification = _classify_facts(manifest)

    if report.leakage_audit["leakage_detected"]:
        report.warnings.append(
            "PARTICIPANT-LEVEL LEAKAGE DETECTED in the provided `datasplit` "
            "column between at least one pair of splits — see "
            "leakage_audit.pairwise_participant_intersections. Do not "
            "proceed to model training until this is resolved."
        )
    if report.leakage_audit["unsplit_row_count"] > 0:
        report.warnings.append(
            f"{report.leakage_audit['unsplit_row_count']} rows "
            f"({report.leakage_audit['unsplit_participant_count']} participants) "
            "have no provided datasplit (expected for the control group — "
            "marked UNAVAILABLE, see docs/dataset.md). The primary evaluation "
            "protocol is StratifiedGroupKFold (src.data.splitting), not this "
            "provided column — see fact_classification.evaluation_protocol."
        )
    if audio_report["n_pending_download"] > 0:
        report.warnings.append(
            f"{audio_report['n_pending_download']} dementia-group rows have "
            "no local audio yet (YouTube videos not yet downloaded) — this "
            "is expected pre-Stage-4 and not an error."
        )
    if report.duplicate_sample_ids:
        report.warnings.append(
            f"{report.duplicate_sample_ids} duplicate sample_id values found "
            "— check the manifest-building logic in dataset_loader.py."
        )
    if report.duplicate_audio_paths:
        report.warnings.append(
            f"{report.duplicate_audio_paths} duplicate audio_path values "
            "found among resolved files."
        )
    if report.duplicate_audio_content_hashes:
        report.warnings.append(
            f"{report.duplicate_audio_content_hashes} audio files are "
            "byte-identical duplicates of another file under a DIFFERENT "
            "path — likely the same recording downloaded/copied twice."
        )
    if report.empty_files:
        report.warnings.append(f"{report.empty_files} resolved audio files are empty (0 bytes).")
    if report.invalid_wav_files:
        report.warnings.append(
            f"{report.invalid_wav_files} .wav files failed the RIFF/WAVE "
            "header check — likely corrupt or mislabeled files."
        )
    if (manifest["participant_id_status"] == "assumed").any():
        n_assumed_participants = manifest.loc[
            manifest["participant_id_status"] == "assumed", "participant_id"
        ].nunique()
        report.warnings.append(
            f"{n_assumed_participants} participant(s) have ASSUMED (not "
            "verified) identity — currently all from the control group, "
            "based on Drive folder names. See fact_classification for detail."
        )

    logger.info(
        "Validation complete: %d rows, schema_ok=%s, leakage_detected=%s, "
        "%d warnings.",
        report.n_rows, report.schema_ok,
        report.leakage_audit.get("leakage_detected"), len(report.warnings),
    )

    if save_report:
        _save_report(report, config)

    return report


def _classify_facts(manifest: pd.DataFrame) -> dict:
    """
    Stage 3 audit requirement: explicitly classify the key dataset facts as
    VERIFIED / ASSUMED / UNAVAILABLE / PROVISIONAL, rather than leaving this
    implicit in scattered comments.
    """
    n_dementia_participants = manifest.loc[manifest["source_group"] == "dementia", "participant_id"].nunique()
    n_control_participants = manifest.loc[manifest["source_group"] == "control", "participant_id"].nunique()

    return {
        "dementia_group_metadata_schema": STATUS_VERIFIED,
        "dementia_group_participant_identity": STATUS_VERIFIED,
        "dementia_group_datasplit": STATUS_VERIFIED,
        "dementia_group_label_subtype": STATUS_VERIFIED,
        "control_group_sheet_schema": STATUS_UNAVAILABLE,
        "control_group_participant_identity": STATUS_ASSUMED,
        "control_group_datasplit": STATUS_UNAVAILABLE,
        "control_group_temporal_bucket": STATUS_UNAVAILABLE,
        "n_dementia_participants_current_run": int(n_dementia_participants),
        "n_control_participants_current_run": int(n_control_participants),
        "evaluation_protocol": (
            "PROVISIONAL: StratifiedGroupKFold over the combined manifest "
            "(src.data.splitting.assign_cv_folds), grouped by participant_id, "
            "stratified by label. The dementia group's provided `datasplit` "
            "is retained as descriptive provenance only, not as the "
            "evaluation partition. See docs/research_methodology.md §13 for "
            "the full justification."
        ),
        "longitudinal_analysis_feasibility": (
            "UNAVAILABLE for the control group (no temporal metadata) and "
            "PROVISIONAL at best for the dementia group (time buckets are "
            "relative to a self-reported 'first symptoms' year of unknown "
            "clinical precision, not a longitudinal recording protocol) — "
            "see docs/research_methodology.md."
        ),
    }


def _save_report(report: ValidationReport, config: dict) -> None:
    from src.utils.config_loader import resolve_path

    out_dir = resolve_path("outputs_reports") if "paths" in config else (
        project_root() / "outputs" / "reports"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "dataset_validation_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, default=str)

    md_path = out_dir / "dataset_validation_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_report_to_markdown(report))

    logger.info("Saved validation report to %s and %s", json_path, md_path)


def _report_to_markdown(report: ValidationReport) -> str:
    lines = [
        "# Dataset Validation Report",
        "",
        f"Generated: {report.generated_at}",
        "",
        f"- Total manifest rows: **{report.n_rows}**",
        f"- Schema OK: **{report.schema_ok}**",
    ]
    if report.schema_issues:
        lines.append("- Schema issues:")
        lines += [f"  - {i}" for i in report.schema_issues]

    lines += [
        "",
        "## Fact classification (VERIFIED / ASSUMED / UNAVAILABLE / PROVISIONAL)",
        "",
        *(f"- `{k}`: **{v}**" for k, v in report.fact_classification.items()),
        "",
        "## Label distribution",
        "",
        *(f"- `{k}`: {v}" for k, v in report.label_distribution.items()),
        f"- Class imbalance ratio (minority/majority): {report.class_imbalance_ratio}",
        "",
        "## Source group distribution",
        "",
        *(f"- `{k}`: {v}" for k, v in report.source_group_distribution.items()),
        "",
        "## Datasplit distribution (provenance only — see evaluation_protocol above)",
        "",
        *(f"- `{k}`: {v}" for k, v in report.datasplit_distribution.items()),
        "",
        "## Participant ID status distribution",
        "",
        *(f"- `{k}`: {v}" for k, v in report.participant_id_status_distribution.items()),
        "",
        "## Recordings per participant",
        "",
        f"- min: {report.recordings_per_participant.get('min')}",
        f"- max: {report.recordings_per_participant.get('max')}",
        f"- mean: {report.recordings_per_participant.get('mean')}",
        "",
        "## Data quality",
        "",
        f"- Missing labels: {report.missing_labels}",
        f"- Missing participant_id: {report.missing_participant_id}",
        f"- Duplicate sample_id: {report.duplicate_sample_ids}",
        f"- Duplicate audio_path: {report.duplicate_audio_paths}",
        f"- Duplicate audio content (byte-identical, different paths): {report.duplicate_audio_content_hashes}",
        f"- Missing audio files (resolved paths that don't exist on disk): {report.missing_audio_files}",
        f"- Empty files (0 bytes): {report.empty_files}",
        f"- Invalid WAV header: {report.invalid_wav_files}",
        f"- Zero-duration audio: {report.zero_duration_audio}",
        f"- Extremely short audio: {report.extremely_short_audio}",
        "",
        "## Leakage audit (provided `datasplit` column)",
        "",
        f"- Group key: `{report.leakage_audit.get('group_key')}`",
        f"- Participant counts by split: {report.leakage_audit.get('participant_counts_by_split')}",
        f"- Unsplit rows: {report.leakage_audit.get('unsplit_row_count')} "
        f"({report.leakage_audit.get('unsplit_participant_count')} participants)",
        f"- **Leakage detected: {report.leakage_audit.get('leakage_detected')}**",
        "",
        "## Warnings",
        "",
        *([f"- {w}" for w in report.warnings] if report.warnings else ["- None"]),
        "",
    ]
    return "\n".join(lines)
