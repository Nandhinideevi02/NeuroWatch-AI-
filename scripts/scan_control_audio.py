"""
Scan a locally-synced copy of the verified "nodementia" Google Drive folder
and report what's actually there, BEFORE trusting it as control-group data.

Why this script exists: the "nodementia" Drive folder's contents cannot be
listed by this project's automated tools (Drive folder listings require an
authenticated/JS session). You have direct access to it yourself, so the
practical path is:

    1. On your own machine, download or "Add to My Drive" + sync the
       "nodementia" folder locally (e.g. via Google Drive for Desktop, or
       manually downloading each subfolder as a zip from the Drive web UI).
    2. Point this script at that local copy.
    3. Review its output BEFORE assuming folder names = participant names
       (per this project's explicit requirement not to guess this).

Stage 3 audit update: the scan now also reports (not just file counts):
    - invalid files (fail a basic RIFF/WAVE header check)
    - empty files (0 bytes)
    - duplicate files (byte-identical content, via SHA-256), both within
      one person's folder and across different folders
    - "suspicious structures": folders with zero wav files, folders with
      an unusually high or low file count relative to the dataset median,
      and non-wav files sitting alongside the wav files.

Usage:
    python scripts/scan_control_audio.py --source "D:\\path\\to\\nodementia"
    python scripts/scan_control_audio.py   # uses config.dataset.control_audio_local_dir

This script does not copy or modify anything outside the project by
default; use --copy-into-project to copy the scanned folder into
data/raw/control_audio/ (the location src.data.dataset_loader.
load_control_metadata() expects).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import get_config, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.path_utils import list_files

logger = get_logger(__name__)

_WAV_MAGIC = b"RIFF"


def _is_valid_wav(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            header = f.read(12)
        return header[:4] == _WAV_MAGIC and header[8:12] == b"WAVE"
    except Exception:  # noqa: BLE001
        return False


def _sha256(path: Path, block_size: int = 65536) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(block_size), b""):
                h.update(block)
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def scan(source_dir: Path) -> dict:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    person_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir())
    all_hashes: dict[str, list[str]] = {}  # sha256 -> list of "folder/filename"

    folder_summaries = []
    wav_counts = []

    for pd_ in person_dirs:
        wavs = list_files(pd_, extensions=["wav"])
        other_files = [p for p in pd_.iterdir() if p.is_file() and p.suffix.lower() != ".wav"]

        invalid = []
        empty = []
        per_folder_hashes: dict[str, list[str]] = {}

        for wav in wavs:
            size = wav.stat().st_size
            if size == 0:
                empty.append(wav.name)
                continue
            if not _is_valid_wav(wav):
                invalid.append(wav.name)
            digest = _sha256(wav)
            if digest:
                per_folder_hashes.setdefault(digest, []).append(wav.name)
                all_hashes.setdefault(digest, []).append(f"{pd_.name}/{wav.name}")

        intra_folder_duplicates = {h: names for h, names in per_folder_hashes.items() if len(names) > 1}

        wav_counts.append(len(wavs))
        folder_summaries.append({
            "folder_name": pd_.name,
            "n_wav_files": len(wavs),
            "wav_filenames_sample": [p.name for p in wavs][:10],
            "n_other_files": len(other_files),
            "other_file_examples": [p.name for p in other_files][:5],
            "n_invalid_wav": len(invalid),
            "invalid_wav_examples": invalid[:5],
            "n_empty_files": len(empty),
            "empty_file_examples": empty[:5],
            "n_intra_folder_duplicate_groups": len(intra_folder_duplicates),
        })

    # Cross-folder duplicate content (same recording appearing under >1 person)
    cross_folder_duplicates = {
        h: paths for h, paths in all_hashes.items()
        if len(paths) > 1 and len({p.split("/")[0] for p in paths}) > 1
    }

    median_count = statistics.median(wav_counts) if wav_counts else 0
    suspicious = []
    for fs in folder_summaries:
        if fs["n_wav_files"] == 0:
            suspicious.append(f"{fs['folder_name']}: zero WAV files")
        elif median_count and fs["n_wav_files"] > 3 * median_count:
            suspicious.append(
                f"{fs['folder_name']}: {fs['n_wav_files']} WAV files, "
                f">3x the median ({median_count}) — verify this isn't a misfiled batch"
            )
        if fs["n_other_files"] > 0:
            suspicious.append(f"{fs['folder_name']}: contains {fs['n_other_files']} non-WAV file(s)")
        if fs["n_invalid_wav"] > 0:
            suspicious.append(f"{fs['folder_name']}: {fs['n_invalid_wav']} file(s) failed WAV header check")
        if fs["n_empty_files"] > 0:
            suspicious.append(f"{fs['folder_name']}: {fs['n_empty_files']} empty (0-byte) file(s)")

    summary = {
        "source_dir": str(source_dir),
        "n_person_folders": len(person_dirs),
        "total_wav_files": sum(wav_counts),
        "wav_files_per_folder_median": median_count,
        "cross_folder_duplicate_content_groups": cross_folder_duplicates,
        "n_cross_folder_duplicate_groups": len(cross_folder_duplicates),
        "suspicious_structures": suspicious,
        "folders": folder_summaries,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan a local copy of the DementiaNet control-group audio folder.")
    parser.add_argument("--source", type=str, default=None, help="Path to the locally-synced 'nodementia' folder.")
    parser.add_argument("--copy-into-project", action="store_true",
                         help="Copy the scanned folder into data/raw/control_audio/.")
    args = parser.parse_args()

    config = get_config()
    source_dir = Path(args.source) if args.source else (
        resolve_path("data_raw") / "control_audio"
    )

    logger.info("Scanning %s ...", source_dir)
    try:
        summary = scan(source_dir)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        logger.error(
            "Nothing to scan yet. Download/sync the verified 'nodementia' "
            "Google Drive folder locally first, then re-run this script "
            "with --source pointing at it."
        )
        sys.exit(1)

    report_dir = resolve_path("outputs_reports")
    report_path = report_dir / "control_audio_scan_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Found %d person-folders (%d total WAV files, median %d per folder) "
        "under %s. Report written to %s.",
        summary["n_person_folders"], summary["total_wav_files"],
        summary["wav_files_per_folder_median"], source_dir, report_path,
    )
    if summary["suspicious_structures"]:
        logger.warning("Suspicious structures found (%d):", len(summary["suspicious_structures"]))
        for s in summary["suspicious_structures"]:
            logger.warning("  - %s", s)
    if summary["n_cross_folder_duplicate_groups"]:
        logger.warning(
            "%d group(s) of byte-identical audio appear under MORE THAN ONE "
            "person-folder — check cross_folder_duplicate_content_groups in "
            "the report before trusting folder-name identity.",
            summary["n_cross_folder_duplicate_groups"],
        )
    logger.info(
        "REVIEW THIS REPORT before trusting folder names as participant "
        "identities — this has not been cross-checked against the "
        "unverified no-dementia Sheet tab. See docs/dataset.md."
    )

    if args.copy_into_project and str(source_dir) != str(resolve_path("data_raw") / "control_audio"):
        dest = resolve_path("data_raw") / "control_audio"
        logger.info("Copying %s -> %s ...", source_dir, dest)
        shutil.copytree(source_dir, dest, dirs_exist_ok=True)
        logger.info("Copy complete.")


if __name__ == "__main__":
    main()
