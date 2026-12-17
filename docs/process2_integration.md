# PROCESS-2 External Validation — Integration Guide

**Status: interface implemented and tested with synthetic data only. NOT
yet run against real PROCESS-2 files** — this sandbox cannot reach
Hugging Face (not on the network allowlist) and no PROCESS-2 files have
been uploaded/shared with this project. Everything below has been
verified to work mechanically (schema validation, one-shot evaluation
using an already-fitted DementiaNet pipeline) on synthetic data shaped
like the assumed schema — it has not been verified against the real
PROCESS-2/CognoSpeak release.

## What this is for

PROCESS-2 is used **exclusively as an independent external validation
set** — never merged into DementiaNet training or cross-validation. The
model is trained and tuned entirely on DementiaNet; PROCESS-2 is only
ever used for a single, final, held-out evaluation of the already-trained
model.

## Assumed schema (VERIFY THIS FIRST)

`src/data/process2_loader.py`'s `ASSUMED_MANIFEST_COLUMNS` currently
expects a manifest CSV with these columns:

- `sample_id` — unique per recording
- `participant_id` — unique per person
- `label` — 0 (no-dementia) or 1 (dementia); if PROCESS-2 encodes this
  differently (e.g. a CognoSpeak severity score or diagnosis string), you
  will need to map it to this binary encoding yourself before calling
  `load_process2_manifest()` — do NOT assume the mapping without checking
  PROCESS-2's actual documentation/codebook.
- `relative_path` — path to the audio file, relative to wherever you keep
  the real PROCESS-2 audio locally (same "raw audio never enters the
  repo" principle as DementiaNet — see `docs/dataset.md`)

**Before using this adapter for real**, inspect your actual downloaded
PROCESS-2 export and confirm whether these column names/semantics match.
If they don't, edit `ASSUMED_MANIFEST_COLUMNS` and the loading logic in
`src/data/process2_loader.py` to match reality — do not force real data
into a schema it doesn't actually have.

## Steps to run real PROCESS-2 external validation locally

1. Complete Stage 5 training first (`scripts/run_stage5_training.py`) —
   this produces `models/xgboost_final.joblib`,
   `models/preprocessing_pipeline.joblib`, `models/feature_names.json`.
2. Download your approved PROCESS-2 access (Hugging Face) locally, and
   build a manifest CSV matching (or adapted to) the schema above. Keep
   the raw PROCESS-2 audio outside this repository, exactly like
   DementiaNet.
3. Run the SAME Stage 4 feature extraction pipeline
   (`src.data.preprocessing`, `src.features.*`) against every PROCESS-2
   recording, producing a feature table via
   `src.features.feature_fusion.build_feature_table()` — this MUST use
   the identical extractor code/config as DementiaNet training, or the
   features are not comparable.
4. Call:
   ```python
   from src.data import process2_loader
   import joblib, json

   manifest = process2_loader.load_process2_manifest("process2_manifest.csv", config)
   report = process2_loader.validate_process2_manifest(manifest)
   # inspect `report` for missing values / duplicate ids / bad labels before continuing

   model = joblib.load("models/xgboost_final.joblib")
   pipeline = joblib.load("models/preprocessing_pipeline.joblib")
   feature_names = json.loads(open("models/feature_names.json").read())

   result = process2_loader.run_external_validation(
       process2_feature_table, model, pipeline, feature_names, config,
   )
   print(result)
   ```
5. Report `result["metrics"]` exactly as computed — do not average it
   with, or otherwise blend it into, the DementiaNet cross-validation
   metrics. It is a separate, external number.

## What NOT to do

- Do not merge PROCESS-2 into DementiaNet's training or CV folds.
- Do not re-fit the preprocessing pipeline (imputer/scaler) on PROCESS-2
  — `run_external_validation()` only calls `.transform()`, matching how a
  real held-out set must be treated.
- Do not fabricate a PROCESS-2 result if the real files aren't available
  yet — this document, and the adapter's tests, use synthetic data
  explicitly labeled as such for exactly this reason.
