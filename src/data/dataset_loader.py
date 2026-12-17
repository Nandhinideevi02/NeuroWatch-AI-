"""
DementiaNet dataset loader — Stage 3 implementation (audited/corrected).

Verification status (see docs/dataset.md for full detail, and the Stage 3
Audit section there for the full reasoning behind this revision):

    DEMENTIA GROUP — VERIFIED. Metadata was transcribed directly from the
    live DementiaNet Google Sheet's "dementia" tab into
    data/raw/dementia_metadata_verified.csv (84 rows). Column names, label
    values, and the per-person `datasplit` assignment are all real and
    verified, not assumed. `participant_id_status = "verified"` for every
    row this loader produces from this source.

    CONTROL (no-dementia) GROUP — schema NOT verified; audio structure
    PARTIALLY verified. Two automated attempts (different HTML extraction
    modes) to read the no-dementia Google Sheet tab both returned only the
    default "dementia" tab's content — Google Sheets serves non-default
    tab content via an authenticated/JS session that a stateless fetch
    cannot reach. This is a confirmed tool limitation, not evidence about
    the tab's content. What IS confirmed (by the user, from their own Drive
    access): a Drive folder named "nodementia" containing per-person
    subfolders with actual WAV files. This loader treats each subfolder
    name as a *working assumption* of participant identity —
    `participant_id_status = "assumed"` on every row from this source, plus
    the legacy `assumed_participant_id = True` boolean kept for backward
    compatibility with Stage 3's original validator checks.

Conceptual identity model (Stage 3 audit correction, see docs/dataset.md
"Participant vs. Recording"):

    participant_id  — the conceptual person identity. For the dementia
                       group this is the verified `name` column. For the
                       control group this is the (unverified) Drive
                       subfolder name.
    speaker_id       — a slugified, filesystem/id-safe DERIVATIVE of
                        participant_id, used only for building file paths
                        and short IDs. It is NOT a separate identity — two
                        different participant_id values are only assumed
                        distinct if their raw strings differ; the slug is
                        purely cosmetic/technical.
    sample_id        — one audio RECORDING (a single YouTube clip or a
                        single WAV file). Multiple sample_id values share
                        one participant_id. Leakage prevention groups by
                        participant_id, never by sample_id.

Public interface:
    load_dementia_metadata(config) -> pandas.DataFrame (long format, one row
        per YouTube URL / temporal bucket / person)
    load_control_metadata(config) -> pandas.DataFrame (one row per WAV file
        found under config.dataset.control_audio_local_dir)
    build_unified_manifest(dementia_df, control_df, config) -> pandas.DataFrame
    get_label_mapping(config) -> dict
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.logging_utils import get_logger
from src.utils.path_utils import project_root, list_files, safe_join

logger = get_logger(__name__)

_URL_SPLIT_RE = re.compile(r"[;,]|\s+(?=https?://)")

# Sentinel strings used instead of None/blank when a value is conceptually
# "not available" rather than "not yet computed" — see Stage 3 audit
# requirement that UNAVAILABLE be explicit, not silently blank.
UNAVAILABLE = "unavailable"


def _slugify(text: str) -> str:
    """Lowercase, hyphen-joined, filesystem/id-safe DERIVATIVE of a
    participant_id. This is a technical convenience, not a separate
    identity — see module docstring."""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def _split_urls(cell: object) -> list[str]:
    """
    Split a metadata cell that may contain zero, one, or several YouTube
    URLs separated inconsistently by commas, semicolons, or whitespace (as
    actually observed in the verified sheet — e.g. "url1 , url2" and
    "url1;url2" both occur).
    """
    if not isinstance(cell, str) or not cell.strip():
        return []
    parts = [p.strip() for p in _URL_SPLIT_RE.split(cell) if p.strip()]
    return [p for p in parts if p.startswith("http")]


def load_dementia_metadata(config: dict) -> pd.DataFrame:
    """
    Load the verified dementia-group metadata CSV and reshape it into long
    format: one row per (person, temporal_bucket, url).

    Includes the `unknown_1/2/3` columns' URLs under a temporal_bucket of
    "unknown_column" rather than discarding them — they are real URLs found
    in the verified sheet, just in undocumented columns (see docs/dataset.md).

    Raises:
        FileNotFoundError: if the verified CSV is missing.
        ValueError: if the CSV's columns don't match the verified schema
            recorded in config.dataset.known_verified_columns_dementia_tab
            (fails loudly rather than silently proceeding with a schema
            drift).
    """
    csv_path = project_root() / config["dataset"]["dementia_metadata_csv"]
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dementia metadata CSV not found at {csv_path}. This file should "
            "have been created during Stage 3 verification "
            "(data/raw/dementia_metadata_verified.csv) — see docs/dataset.md."
        )

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    expected_cols = list(config["dataset"]["known_verified_columns_dementia_tab"])
    actual_cols = list(df.columns)
    if actual_cols != expected_cols:
        raise ValueError(
            "dementia_metadata_verified.csv columns do not match the verified "
            f"schema.\nExpected: {expected_cols}\nActual:   {actual_cols}\n"
            "Refusing to proceed — update config.dataset."
            "known_verified_columns_dementia_tab only after re-verifying "
            "against the live source."
        )

    bucket_cols: dict = config["dataset"]["temporal_bucket_columns"]
    extra_url_cols = ["unknown_1", "unknown_2", "unknown_3"]

    def _row_dict(person, speaker_id, row, bucket_label, url, documented):
        return {
            "participant_id": person,
            "speaker_id": speaker_id,
            "participant_id_status": "verified",
            "assumed_participant_id": False,  # legacy flag, kept for compatibility
            "dementia_type": row["dementia_type"],
            "birth": row["birth"] or None,
            "death": row["death"] or None,
            "first_symptoms": row["first_symptoms"] or None,
            "gender": row["gender"] or None,
            "ethnicity": row["ethnicity"] or None,
            "datasplit": row["datasplit"] or None,
            "temporal_bucket": bucket_label,
            "source_url": url,
            "url_column_documented": documented,
        }

    long_rows = []
    for _, row in df.iterrows():
        person = row["name"]
        speaker_id = _slugify(person)

        for col, bucket_label in bucket_cols.items():
            for url in _split_urls(row.get(col, "")):
                long_rows.append(_row_dict(person, speaker_id, row, bucket_label, url, True))

        for col in extra_url_cols:
            for url in _split_urls(row.get(col, "")):
                long_rows.append(_row_dict(person, speaker_id, row, "unknown_column", url, False))

    result = pd.DataFrame(long_rows)
    n_people = df["name"].nunique()
    n_rows = len(result)
    logger.info(
        "Loaded dementia metadata: %d people -> %d (person, bucket, url) rows.",
        n_people, n_rows,
    )
    # Self-check against the numbers documented in docs/dataset.md, so any
    # future edit to the CSV that silently changes these counts is caught.
    if n_people != 84:
        logger.warning(
            "Dementia participant count is %d, not the previously-documented "
            "84 — if you edited dementia_metadata_verified.csv, update "
            "docs/dataset.md and docs/research_methodology.md to match.",
            n_people,
        )
    return result


def load_control_metadata(config: dict) -> pd.DataFrame:
    """
    Build control-group metadata by scanning a LOCAL directory of per-person
    subfolders containing WAV files. This directory must be populated
    manually (see data/README.md) by downloading/syncing the verified
    "nodementia" Google Drive folder — Drive folder contents cannot be
    listed by this project's automated tools.

    IMPORTANT: each subfolder's name is used as a *working assumption* of
    participant identity (`participant_id_status = "assumed"`,
    `assumed_participant_id = True`). This has NOT been cross-checked
    against the no-dementia Sheet tab, because that tab's content is not
    accessible to this project's tools (confirmed via two independent fetch
    attempts — see module docstring). If/when you obtain the no-dementia
    tab's actual columns, re-run cross-validation here before trusting this
    mapping for anything beyond a first pass.

    `datasplit` and `temporal_bucket` are set to the explicit sentinel
    string "unavailable" (not None/blank) for every control row, per the
    Stage 3 audit requirement that unavailable information be marked
    explicitly rather than silently left blank or inferred from filenames.

    Returns:
        An empty DataFrame (with the correct columns) if the directory does
        not exist or contains no subfolders — this is treated as "not yet
        populated," not an error, so the rest of the pipeline can run in a
        dementia-only mode while you're still assembling control audio.
    """
    control_dir = project_root() / config["dataset"]["control_audio_local_dir"]
    columns = [
        "participant_id", "speaker_id", "participant_id_status",
        "assumed_participant_id", "dementia_type", "audio_path", "source_folder",
    ]

    if not control_dir.is_dir():
        logger.warning(
            "Control audio directory not found at %s. Returning an empty "
            "control-group manifest. See data/README.md for how to populate "
            "it — this is expected until you've synced the verified "
            "'nodementia' Drive folder locally.",
            control_dir,
        )
        return pd.DataFrame(columns=columns)

    rows = []
    person_dirs = sorted(p for p in control_dir.iterdir() if p.is_dir())
    if not person_dirs:
        logger.warning(
            "Control audio directory %s exists but contains no subfolders.",
            control_dir,
        )
        return pd.DataFrame(columns=columns)

    for person_dir in person_dirs:
        wav_files = list_files(person_dir, extensions=["wav"])
        if not wav_files:
            logger.warning(
                "Control subfolder '%s' contains no .wav files — skipping "
                "but not silently: this is logged as a data-quality note.",
                person_dir.name,
            )
            continue
        for wav_path in wav_files:
            rows.append({
                "participant_id": person_dir.name,      # ASSUMED identity, not verified
                "speaker_id": _slugify(person_dir.name),
                "participant_id_status": "assumed",
                "assumed_participant_id": True,
                "dementia_type": "no_dementia",
                "audio_path": str(safe_join(control_dir, person_dir.name, wav_path.name)),
                "source_folder": person_dir.name,
            })

    result = pd.DataFrame(rows, columns=columns)
    logger.info(
        "Loaded control metadata from local scan: %d person-folders -> %d wav files.",
        len(person_dirs), len(result),
    )
    return result


def get_label_mapping(config: dict) -> dict:
    """
    Return the finalized binary label mapping (see config.dataset.label_mapping
    and docs/dataset.md "Labeling Implication"). All dementia subtypes
    collapse to the positive class; this is a documented simplification,
    not an oversight. `original_condition` is preserved separately in the
    manifest specifically so it is NOT confused with the binary label, and
    per the Stage 3 audit, must not be used as a predictive feature unless
    a separate, explicitly-designed experiment decides to do so (see
    config.dataset.label_mapping.exclude_original_condition_as_feature).
    """
    lm = config["dataset"]["label_mapping"]
    return {
        lm["positive_class_name"]: lm["positive_value"],
        lm["negative_class_name"]: lm["negative_value"],
    }


def build_unified_manifest(
    dementia_df: pd.DataFrame,
    control_df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """
    Combine the dementia (long-format, URL-based, pre-download) and control
    (local WAV-file-based) metadata into the unified manifest schema:

        sample_id, participant_id, speaker_id, participant_id_status,
        audio_path, label, original_condition, source_group, datasplit,
        temporal_bucket, language, duration, assumed_participant_id

    `audio_path` and `duration` are None for dementia-group rows until the
    corresponding YouTube video has actually been downloaded (see
    scripts/download_audio.py) — this manifest can be (and is meant to be)
    built and validated BEFORE any audio download happens, so schema/label/
    leakage issues can be caught early.

    `language` is included per the manifest spec but is always None here:
    the verified dementia sheet's `language` column was present but
    unpopulated in every inspected row, and the control group has no
    verified language metadata either.

    `datasplit` for the CONTROL group is the explicit sentinel
    "unavailable" (see load_control_metadata), preserved through to the
    manifest and NOT used for train/valid/test partitioning — see
    src/data/splitting.py for the actual cross-validation strategy adopted
    after the Stage 3 audit.
    """
    label_map = get_label_mapping(config)
    positive_label = label_map[config["dataset"]["label_mapping"]["positive_class_name"]]
    negative_label = label_map[config["dataset"]["label_mapping"]["negative_class_name"]]

    dem_rows = []
    for i, row in dementia_df.iterrows():
        dem_rows.append({
            "sample_id": f"dem__{row['speaker_id']}__{row['temporal_bucket']}__{i}",
            "participant_id": row["participant_id"],
            "speaker_id": row["speaker_id"],
            "participant_id_status": row["participant_id_status"],
            "assumed_participant_id": row["assumed_participant_id"],
            "audio_path": None,  # pending download — see scripts/download_audio.py
            "source_url": row["source_url"],
            "label": positive_label,
            "original_condition": row["dementia_type"],
            "source_group": "dementia",
            "datasplit": row["datasplit"],
            "temporal_bucket": row["temporal_bucket"],
            "language": None,
            "duration": None,  # unknown until downloaded
        })

    ctrl_rows = []
    for i, row in control_df.iterrows():
        duration = _try_get_duration(row["audio_path"])
        ctrl_rows.append({
            "sample_id": f"ctrl__{row['speaker_id']}__{i}",
            "participant_id": row["participant_id"],
            "speaker_id": row["speaker_id"],
            "participant_id_status": row["participant_id_status"],
            "assumed_participant_id": row["assumed_participant_id"],
            "audio_path": row["audio_path"],
            "source_url": None,
            "label": negative_label,
            "original_condition": row["dementia_type"],
            "source_group": "control",
            "datasplit": UNAVAILABLE,
            "temporal_bucket": UNAVAILABLE,
            "language": None,
            "duration": duration,
        })

    manifest = pd.DataFrame(dem_rows + ctrl_rows)
    logger.info(
        "Built unified manifest: %d dementia rows + %d control rows = %d total.",
        len(dem_rows), len(ctrl_rows), len(manifest),
    )
    return manifest


def _try_get_duration(audio_path: Optional[str]) -> Optional[float]:
    """
    Best-effort audio duration lookup using soundfile, if the file exists
    and is readable. Returns None on any failure rather than raising —
    duration is a nice-to-have in the manifest, not a hard requirement at
    this stage (real validation happens in dataset_validator.py).
    """
    if not audio_path:
        return None
    path = Path(audio_path)
    if not path.is_file():
        return None
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return round(info.frames / info.samplerate, 3)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, best-effort only
        logger.debug("Could not read duration for %s: %s", path, exc)
        return None
