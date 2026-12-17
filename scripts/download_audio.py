"""
Download dementia-group audio from the verified YouTube URLs in
data/raw/dementia_metadata_verified.csv, via yt-dlp.

This is real, runnable code — but it CANNOT be executed inside this
project's development/analysis sandbox, because that environment's network
access is restricted to a small allowlist (PyPI, npm, GitHub, etc.) that
does not include youtube.com. You must run this on your own Windows/VS Code
machine, which has normal internet access.

Usage:
    python scripts/download_audio.py
    python scripts/download_audio.py --limit 5      # smoke-test with 5 people first
    python scripts/download_audio.py --dry-run       # just print what would be downloaded

Output:
    One WAV file per downloaded clip under
    data/raw/dementia_audio/<speaker_id>/<temporal_bucket>__<video_id>.wav

Behavior:
    - Skips a URL if the corresponding output file already exists (safe to
      re-run / resume).
    - Logs (does not crash on) failed downloads — dead/removed YouTube
      videos are an expected, documented dataset limitation (see
      docs/dataset.md), not a bug in this script. A summary of failures is
      printed at the end and written to outputs/reports/audio_download_report.json.
    - Converts to the project's configured sample rate/mono WAV via yt-dlp's
      ffmpeg postprocessor, so output is immediately usable by
      src/data/preprocessing.py without a separate resampling pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/download_audio.py`

from src.data.dataset_loader import load_dementia_metadata
from src.utils.config_loader import get_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def check_yt_dlp_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return False


def download_one(url: str, out_path: Path, sample_rate: int, dry_run: bool = False) -> tuple[bool, str]:
    """
    Download a single YouTube URL as a WAV file at `out_path`.

    Returns:
        (success, message)
    """
    if out_path.exists():
        return True, "already exists, skipped"

    if dry_run:
        return True, f"[dry-run] would download to {out_path}"

    import yt_dlp

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_path.with_suffix("")),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
        "postprocessor_args": ["-ar", str(sample_rate), "-ac", "1"],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return True, "downloaded"
    except Exception as exc:  # noqa: BLE001 - we want to catch and log every failure mode
        return False, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DementiaNet dementia-group audio via yt-dlp.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N people (smoke test).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned downloads without downloading.")
    args = parser.parse_args()

    if not args.dry_run and not check_yt_dlp_available():
        logger.error(
            "yt-dlp is not installed. Run: pip install -r requirements.txt "
            "(yt-dlp is listed there), or `pip install yt-dlp` directly."
        )
        sys.exit(1)

    config = get_config()
    sample_rate = config["audio"]["target_sample_rate"]

    metadata = load_dementia_metadata(config)
    if args.limit:
        keep_speakers = metadata["speaker_id"].drop_duplicates().head(args.limit)
        metadata = metadata[metadata["speaker_id"].isin(keep_speakers)]

    audio_dir = resolve_path("data_raw") / "dementia_audio"
    results = []

    logger.info("Processing %d (person, bucket, url) rows...", len(metadata))
    for i, row in metadata.iterrows():
        speaker_dir = audio_dir / row["speaker_id"]
        video_id_guess = row["source_url"].rstrip("/").split("/")[-1].split("=")[-1][:16]
        out_path = speaker_dir / f"{row['temporal_bucket']}__{video_id_guess}.wav"

        success, message = download_one(row["source_url"], out_path, sample_rate, dry_run=args.dry_run)
        results.append({
            "speaker_id": row["speaker_id"],
            "url": row["source_url"],
            "temporal_bucket": row["temporal_bucket"],
            "output_path": str(out_path),
            "success": success,
            "message": message,
        })
        status = "OK" if success else "FAILED"
        logger.info("[%s] %s (%s): %s", status, row["speaker_id"], row["temporal_bucket"], message)

    n_ok = sum(r["success"] for r in results)
    n_fail = len(results) - n_ok
    logger.info("Done. %d succeeded, %d failed out of %d.", n_ok, n_fail, len(results))

    report_dir = resolve_path("outputs_reports")
    report_path = report_dir / "audio_download_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Wrote download report to %s", report_path)

    if n_fail > 0:
        logger.warning(
            "%d URLs failed to download — check %s for details. Common "
            "causes: video deleted/private (expected, documented dataset "
            "limitation), or a transient network error (safe to re-run this "
            "script; already-downloaded files are skipped).",
            n_fail, report_path,
        )


if __name__ == "__main__":
    main()
