# Dataset Documentation — DementiaNet

> Status: verified against the live repository and linked Google Sheet in
> Stage 1, with full metadata capture and control-group investigation
> completed in Stage 3, of this project (see chat history / project log for
> the raw fetches). Anything not explicitly marked "verified" below is
> either pending or drawn from a third-party source, clearly labeled as
> such.

## Stage 4→5 Checkpoint — Real Audio Ingested and Reconciled

The DementiaNet audio dataset was downloaded and audited locally. The raw audio files and participant-level metadata are not included in this repository.

The local audit identified the following aggregate dataset statistics:

| Metric | Count |
|---|---:|
| Total recordings | 455 |
| Dementia recordings | 131 |
| No-dementia recordings | 324 |
| Unique participants | 215 |
| Dementia participants | 84 |
| No-dementia participants | 131 |

### Data validation

The local audit checked:
- Audio file readability and integrity.
- Recording duration and audio characteristics.
- Duplicate recordings using SHA-256 hashes.
- Participant identity consistency.
- Dataset label consistency.
- Metadata reconciliation where verified metadata was available.

### Metadata limitations

The dementia group had available metadata, while equivalent verified metadata for the control group was not available during this project stage.

Control-group participant identities were therefore treated as assumed rather than independently verified. This limitation is explicitly represented in the data-processing pipeline.

### Reproducibility and privacy

The canonical dataset manifest and participant-level audit files are retained locally and excluded from GitHub.

The repository includes the processing code, configuration, tests, documentation and non-identifying aggregate reconciliation information. The original audio dataset must be obtained separately and configured through the local project configuration.

The project does not distribute raw audio or participant-level metadata.

## Official Source

- Repository: <https://github.com/shreyasgite/dementianet>
- License: MIT (repository content). **Verified**: the repository itself
  contains only `README.md` and `LICENSE` — no code, no CSV, no audio is
  hosted in the repo.
- Author contact (from README): `hey@tuul.ai`

## What the dataset actually is (verified from README + linked Sheet)

DementiaNet is a **person-level, longitudinal, YouTube-scraped spontaneous
speech dataset** for dementia screening, built by pairing:

- **Dementia-positive individuals**: public figures/celebrities with a
  confirmed dementia diagnosis (of various etiologies — see below).
- **No-dementia (control) individuals**: public figures who lived to an
  advanced age (record author's stated threshold: 90+, or currently 85+ and
  active) with no documented cognitive decline.

The author's own README states approximately 100 individuals per group —
**this is the author's claim, not something I independently counted for the
full dataset.**

## Access Mechanism (verified — all links are direct, no approval wall
encountered when I fetched them)

| Asset | Link type | Verified? |
|---|---|---|
| Metadata (names, labels, YouTube URLs, demographics, datasplit) | Google Sheet, view-only | ✅ opened and read directly |
| Dementia audio clips | Google Drive folder | Link confirmed; folder contents not enumerable via automated fetch |
| No-dementia audio clips | Google Drive folder | Link confirmed; folder contents not enumerable via automated fetch |
| `train_dm.csv` | Google Drive file | Filename confirmed via Drive viewer; contents not readable via automated fetch |
| `valid_dm.csv` | Google Drive file | Filename confirmed via Drive viewer; contents not readable via automated fetch |
| Colab starter code | Google Drive folder | Link present in README; not fetched/verified |

The README also states: *"Note that this is a preliminary release. The raw
data used for constructing the data sets and the youtube URLs are available
upon request."* This is somewhat in tension with the fact that the Sheet
(containing YouTube URLs) was directly viewable without a request — treat
this note as an unresolved ambiguity, not as evidence either way, until
you've attempted the actual download workflow yourself.

## Verified Schema — Dementia Tab

Columns actually observed when the Google Sheet was opened:

| Column | Notes |
|---|---|
| `name` | Acts as the person-level identifier. **There is no separate numeric participant ID** — use `name` as the grouping key for leakage-safe splitting. |
| `dementia type` | **Not binary.** Observed values include: `Alzheimer`, `Dementia`, `Lewy body`, `Parkinson`, `Primary progressive aphasia`. |
| `birth`, `death` | Year values (some rows show `present` for death, meaning the person is still alive as of the sheet's last update). |
| `first symptoms` | Year of first symptom onset (per the dataset author's research). |
| `URLs after symptoms`, `5 years`, `5 < 10 years`, `10 < 15 years` | YouTube URLs for that person's speech sample in that time bucket. **Multiple URLs sometimes appear in a single cell**, comma/space-separated. |
| `gender` | e.g. `male`, `female`. Occasionally blank. |
| `ethnicity` | e.g. `Caucasian/White`, `Black/African American`, `Asian`, `Indian Subcontinent`. Occasionally blank. |
| `datasplit` | **Already assigned per person**: `train`, `valid`, or `test`. |
| `language` | Column present; not populated in the rows inspected. |
| `unknown 1`, `unknown 2`, `unknown 3` | Undocumented; a couple of rows had stray extra YouTube URLs in these columns. Not to be used unless their meaning can be independently determined. |

## ⚠️ Not Yet Verified — Control (no-dementia) Tab

The Google Sheet has multiple tabs; only the dementia-positive tab rendered
during the Stage 1 automated fetch. **The no-dementia tab's column schema
has not been confirmed.** `config/config.yaml -> dataset.column_mapping` and
`known_verified_columns_control_tab` are left `null` specifically because of
this. `src/data/dataset_loader.py` raises `NotImplementedError` rather than
guess at this schema. This must be resolved (by manually opening the sheet)
before Stage 3 implementation begins.

## Labeling Implication (important, not obvious from the original project brief)

Because `dementia type` is multi-valued rather than a clean binary flag, the
project must make and document an explicit decision, e.g.:
- **Option A (binary):** collapse all of `Alzheimer / Dementia / Lewy body /
  Parkinson / Primary progressive aphasia` into one "dementia-positive"
  class vs. the control group. Simpler, matches the project's stated binary
  screening framing, but discards clinically meaningful subtype
  differences — and note that grouping "Parkinson" under a dementia label is
  itself a modeling simplification worth flagging, since Parkinson's disease
  alone is not dementia (though Parkinson's disease dementia exists).
- **Option B (multi-class):** predict etiology directly. Almost certainly
  infeasible given the small per-subtype sample counts once the dataset is
  actually assembled — to be confirmed with real counts, not assumed.

This decision will be finalized in Stage 3 and documented here and in
`docs/research_methodology.md` — not decided silently in code.

## Third-Party Corroboration (context only, not our numbers)

A 2025 IEEE APSIPA paper using this dataset reports having assembled 227
training and 48 validation samples (106 dementia / 121 control in training;
20 dementia / 28 control in test), across 141 unique speakers, all in WAV
format, and used XGBoost as their classifier. **These are that paper's own
derived numbers from their own download/cleaning process — our project will
report its own actual counts once the pipeline runs, not these.**

## Documented Limitations (carried into methodology discussion)

- Not a clinically-collected dataset; labels derive from public/biographical
  confirmation of diagnosis, not a standardized clinical assessment.
- Multi-etiology "dementia" label (see above).
- Strong selection bias: subjects are famous people with available YouTube
  interviews — skews toward certain professions, likely skews male, likely
  skews Western/English-language public figures.
- Heterogeneous recording conditions (different eras, microphones, broadcast
  processing) — a real confound for acoustic features specifically.
- Small overall scale (on the order of a few hundred recordings at most,
  fewer once dead YouTube links are excluded).
- No standardized speech-elicitation task (unlike, e.g., DementiaBank's
  picture-description paradigm) — topic/context varies clip to clip.
- `unknown 1/2/3` columns are undocumented.

## Legal / Redistribution Note

This is **not legal advice**. Because the underlying audio is scraped from
YouTube of real, named individuals, this project does not redistribute raw
audio in the repository — only metadata, video IDs/URLs (already public in
the dataset author's own sheet), extracted numerical features, and code. See
`.gitignore` and `data/README.md`.

## Stage 3 AUDIT (correction pass, after initial Stage 3 implementation)

A follow-up audit reviewed the initial Stage 3 implementation before any
audio download or modeling began. Two additional legitimate attempts (via
different HTML extraction modes) were made to read the no-dementia Sheet
tab; both confirmed the same limitation as Stage 1 — only the default
"dementia" tab's content is reachable without an authenticated session.
**No authentication bypass was attempted, per project rules.**

### What changed as a result of the audit

1. **Identity model clarified.** The manifest now distinguishes
   `participant_id` (conceptual person identity — verified `name` for
   dementia, assumed Drive-folder name for control) from `speaker_id` (a
   slugified filesystem-safe *derivative* of participant_id, not a separate
   identity) from `sample_id` (one recording). Every row also carries
   `participant_id_status` (`"verified"` or `"assumed"`).
2. **Evaluation protocol changed.** See
   `docs/research_methodology.md` §13 for full justification: the project
   no longer plans to "honor the dementia split + invent a control split."
   It uses `StratifiedGroupKFold` (grouped by `participant_id`, stratified
   by `label`) over the full combined dataset instead, implemented in the
   new `src/data/splitting.py`. The dementia group's provided `datasplit`
   is retained in the manifest as descriptive provenance only.
3. **Explicit UNAVAILABLE sentinel.** Control-group `datasplit` and
   `temporal_bucket` are now the literal string `"unavailable"`, not a
   silent `None`/blank — so any downstream code that forgets to check for
   this will visibly break instead of quietly treating it as a valid value.
4. **Validator now classifies facts explicitly** as VERIFIED / ASSUMED /
   UNAVAILABLE / PROVISIONAL (see `src.data.dataset_validator._classify_facts`
   and the "Fact classification" section of every generated validation
   report), plus new checks: empty files, invalid WAV headers, byte-identical
   duplicate content (via SHA-256, not just duplicate paths), and
   recordings-per-participant statistics.
5. **Control-audio scanner extended** (`scripts/scan_control_audio.py`) to
   also report invalid/empty/duplicate files and flag "suspicious
   structures" (e.g. a folder with far more files than the median, or
   non-WAV files mixed in) — for you to review before trusting the folder
   structure at all.
6. **`original_condition` vs. binary `label` reinforced**: the config now
   has an explicit `dataset.label_mapping.exclude_original_condition_as_feature:
   true` flag, so a future Stage 5 feature-engineering pass cannot
   accidentally leak the (multi-etiology) subtype label into the model
   inputs without a deliberate, separate decision to do so.
7. **Numbers re-verified, unchanged:** 84 dementia participants, 146 URLs,
   68/14/2 train/valid/test (provenance split) — re-confirmed correct
   against the actual generated CSV and loader code during this audit, not
   just asserted.

### Exact manual action needed from you (if you want the no-dementia tab
resolved, though it is not currently blocking progress)

Since I cannot reach the "no dementia" tab automatically, please do ONE of
the following and share the result:
- Open the Sheet yourself, click the **"no dementia"** tab at the bottom,
  and either (a) use **File → Download → Comma-separated values (.csv)**
  (this downloads only the currently active tab) and share that file, or
  (b) simply copy the visible column headers and a few sample rows into
  chat.
- Alternatively, if you have edit rights on the sheet (unlikely, since it's
  the original author's), **File → Share → Publish to web**, choose the
  "no dementia" sheet specifically, and share the resulting public export
  link — this is a legitimate, owner-initiated export mechanism, not an
  access-control bypass.

This is genuinely optional for progress (the control group is fully usable
via the local WAV-folder scan instead), but resolving it would let us
upgrade `control_group_participant_identity` from ASSUMED to VERIFIED and
potentially add real control-group demographic/temporal metadata.

## Secondary / Benchmark Datasets (not used, mentioned for future work)

- **DementiaBank / Pitt Corpus**: per the same third-party paper, contains
  117 people diagnosed with Alzheimer's Disease and 93 healthy controls
  performing a picture-description task. Access is via TalkBank/DementiaBank
  and typically requires a data-use agreement — **access terms not
  independently verified in this project**; check current terms before use.
- **ADReSS / ADReSSo**: well-known Alzheimer's-speech challenge datasets.
  **Access terms not verified in this project.**
