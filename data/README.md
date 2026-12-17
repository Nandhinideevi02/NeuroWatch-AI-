# Data Directory

This directory is intentionally **not** populated with raw audio or full
dataset dumps in version control — see `.gitignore`. Redistributing scraped
YouTube audio of named public figures in a public GitHub repository is not
appropriate; the correct approach is to check in metadata and code only, and
let each user (re)download audio themselves.

## Structure

```
data/
├── raw/         # Metadata CSV(s) exported from the verified DementiaNet
│                # Google Sheet, and downloaded raw audio (audio itself is
│                # gitignored — only small metadata CSVs should be committed).
├── interim/     # Intermediate artifacts: resampled/normalized audio,
│                # Whisper transcripts, per-sample raw feature dumps before
│                # fusion. Gitignored.
└── processed/   # Final fused feature table(s) ready for modeling
                 # (e.g. processed/features.parquet). Gitignored — regenerate
                 # via the feature-extraction pipeline, don't hand-edit.
```

## Dataset status (Stage 4→5 checkpoint — real audio ingested)

- **Primary dataset:** [DementiaNet](https://github.com/shreyasgite/dementianet)
  (Shreyas Gite, MIT-licensed repository).
- **Real audio has been downloaded locally by the user** for all three
  groups (`dementia/`, `nodementia/`, `nodementia1/`, ~4.2GB total) and
  inventoried with the project's standalone, read-only `dataset_audit.py`
  script. That script's three small output files are committed here:
  `dataset_manifest_raw.csv`, `dataset_audit_report.txt`,
  `dataset_audit_summary.json` — **the raw audio itself is not, and never
  will be, part of this repository.**
- **Verified counts from that real scan:** 84 dementia participants / 131
  recordings; 55 `nodementia` + 104 `nodementia1` participant folders, with
  28 overlapping people (confirmed to have different recordings in each
  folder) merging to 131 unique no-dementia participants; 215 unique
  participants and 455 recordings total. Zero corrupt files, zero
  duplicates, zero exclusions. See `docs/dataset.md` "Stage 4→5 Checkpoint"
  for the full breakdown, and `data/raw/dataset_audit_report.txt` for the
  complete per-participant overlap detail.
- **Canonical manifest:** `data/processed/canonical_manifest.csv` (455
  rows) — the dementia group's 131 recordings are reconciled 1:1 against
  `dementia_metadata_verified.csv`; the no-dementia group has no verified
  metadata source in this project, so its provenance fields are explicitly
  `None`, never fabricated. Regenerate via:
  ```python
  from src.data.manifest_reconciliation import build_canonical_manifest, save_canonical_manifest, save_reconciliation_report
  df, report = build_canonical_manifest(config)
  save_canonical_manifest(df, config)
  save_reconciliation_report(report, config)
  ```
- See `docs/dataset.md` for the full verified/unverified breakdown and
  `src/data/manifest_reconciliation.py`'s module docstring for exactly
  which manifest columns are provenance-only vs. eligible to reach the
  feature-fusion pipeline (only `sample_id`/`participant_id`/`label`/
  `source_group`/`original_condition` — never raw folder names, paths,
  hashes, or subtype/demographic fields).
- **Provenance note:** see `docs/dataset.md` "Stage 4→5 Checkpoint" for a
  transparency note about unexplained pre-existing files found in this
  project directory during this checkpoint and why they were not used.

## Original per-group ingestion scripts (superseded by the audit-script
## workflow above, kept for reference / re-ingestion if the dataset changes)


## How to populate this directory (manual steps, by design)

### Dementia group (YouTube URLs → audio)
```powershell
python scripts/download_audio.py --dry-run     # see what would happen first
python scripts/download_audio.py --limit 5     # smoke-test with 5 people
python scripts/download_audio.py               # full run
```
This downloads into `data/raw/dementia_audio/<speaker_id>/...wav`. Some
URLs will fail (deleted/private videos) — this is expected and logged to
`outputs/reports/audio_download_report.json`, not silently ignored.

### Control group (already-downloaded WAV files on Google Drive)
1. On your own machine (with normal internet + Drive access), download or
   sync the verified **"nodementia"** Drive folder locally.
2. Run the scanner to see exactly what's in it before trusting it:
   ```powershell
   python scripts/scan_control_audio.py --source "D:\path\to\nodementia"
   ```
   Review `outputs/reports/control_audio_scan_report.json` — check that
   folder names look like plausible person names and that each folder has
   a reasonable number of WAV files.
3. Once you're satisfied, copy it into the project (or re-run the scanner
   with `--copy-into-project`):
   ```powershell
   python scripts/scan_control_audio.py --source "D:\path\to\nodementia" --copy-into-project
   ```
   This populates `data/raw/control_audio/<folder_name>/*.wav`, which
   `src/data/dataset_loader.load_control_metadata()` expects.

Do not commit anything under `data/raw/dementia_audio/`,
`data/raw/control_audio/`, `data/interim/`, or `data/processed/` — they are
gitignored on purpose (see the dataset's redistribution note above).
