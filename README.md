# NeuroWatch AI

**Explainable Speech-Based Cognitive Decline Screening Using Machine Learning**

> **RESEARCH SCREENING ONLY — NOT A MEDICAL DIAGNOSIS.** NeuroWatch AI is a
> research prototype for preliminary cognitive-decline screening based on
> speech characteristics. It is not a medical diagnostic system and should
> not replace evaluation by a qualified healthcare professional.

> **Project status:** Core Stage 5 training, Stage 6 explainability/experiments,
> real single-recording inference, Streamlit UI, and PDF report generation are
> implemented in this package. The supplied project package contains code and
> small metadata artifacts, but trained model binaries and the real DementiaNet
> audio are machine-local and must be generated/kept on the machine where the
> demo is run. No real-world accuracy claim is made by the software itself.

---

## 1. Project Overview

NeuroWatch AI is a final-year M.Tech research project investigating whether
a fusion of linguistic, semantic, acoustic, and temporal speech features —
combined with gradient-boosted tree models (XGBoost, LightGBM) and
rigorously evaluated explainability (SHAP + explanation-stability analysis)
— can support preliminary, research-level screening for cognitive decline
from spontaneous speech.

## 2. Motivation

See `docs/research_methodology.md` §2.

## 3. Research Problem

See `docs/research_methodology.md` §1.

## 4. Research Gap

See `docs/research_methodology.md` §3.

## 5. Objectives

See `docs/research_methodology.md` §4.

## 6. Proposed Methodology

See `docs/research_methodology.md` (full document) and `docs/architecture.md`.

## 7. Research Contribution

See `docs/research_methodology.md` §16.

## 8. Novelty

1. Multi-domain speech feature fusion.
2. Instance-level SHAP explainability (non-causal wording, strictly enforced).
3. Explanation stability analysis across CV folds.
4. Feature-group ablation study.

## 9. System Architecture

See `docs/architecture.md` for full data-flow diagrams and component
responsibilities.

## 10. Dataset

**Primary dataset:** [DementiaNet](https://github.com/shreyasgite/dementianet)
(Shreyas Gite). Full verified/unverified breakdown in `docs/dataset.md`.

## 11. Verified Dataset Source

See `docs/dataset.md` §"Official Source" and §"Access Mechanism."

## 12. Dataset Access Procedure

See `docs/dataset.md` §"Access Mechanism" and `data/README.md`.

## 13. Dataset Limitations

See `docs/dataset.md` §"Documented Limitations."

## 14. Folder Structure

```
NeuroWatch-AI/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── app.py
├── train.py
├── predict.py
├── config.yaml
├── config/
│   └── config.yaml
├── data/
│   ├── raw/ | interim/ | processed/
│   └── README.md
├── models/
├── src/
│   ├── data/ speech/ features/ models/ explainability/ experiments/ utils/
├── notebooks/
├── outputs/
│   ├── figures/ | metrics/ | reports/
├── docs/
│   ├── research_methodology.md | architecture.md | dataset.md | experiments.md
└── tests/
```

Run `find . -type f | sort` from the project root for the exact current
file listing.

## 15. Technology Stack

Python 3.10/3.11 · yt-dlp · openai-whisper + torch (CPU) · spaCy ·
sentence-transformers · librosa · XGBoost · LightGBM · SHAP · scikit-learn ·
imbalanced-learn · Streamlit · fpdf2 · pytest. See `requirements.txt` for
full details and version-pinning rationale.

## 16. Installation

```bash
git clone <your-fork-url> NeuroWatch-AI
cd NeuroWatch-AI
python -m venv venv
```

## 17. Windows Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 18. spaCy Setup

```powershell
python -m spacy download en_core_web_sm
```

## 19. Whisper Setup

`pip install openai-whisper torch` — the model weights for the size
configured in `config/config.yaml -> whisper.model_size` (default: `base`)
are downloaded automatically on first use. CPU execution is the default
and does not require a GPU.

> **Verified environment note (Stage 4):** in the Stage 4 development
> sandbox, `pip install torch` failed with `OSError: No space left on
> device` — PyPI's current CPU-capable `torch` wheel for Linux declares a
> full set of NVIDIA CUDA shared-library packages as hard dependencies
> even when no GPU is used, and that combined download/install exceeded
> the sandbox's disk quota on two separate attempts. This is a disk-space
> constraint of that specific sandbox, not a network restriction and not a
> code defect — install on a machine with a few GB of free disk and it is
> expected to work normally. See `src/speech/transcription.py`'s module
> docstring for the full detail, including why this should not be
> attributed to a missing `transformers` (HuggingFace) dependency — that
> is a different library and was not the cause here.

## 20. Dataset Setup

See `data/README.md` and `docs/dataset.md`. **Manual step by design:** open
the DementiaNet Google Sheet (linked from the upstream repo README), export
metadata to `data/raw/`, then (once available in Stage 3+) run the audio
download script.

## 21. Training (Stage 5)

Real, runnable — but requires the real ~4.2GB DementiaNet audio on your
own machine (never uploaded to this project's dev sandbox; see
`docs/dataset.md`):

```powershell
python scripts\run_stage5_training.py --audio-root "D:\OneDrive\Desktop\dementiaNet" --limit 10
python scripts\run_stage5_training.py --audio-root "D:\OneDrive\Desktop\dementiaNet"
```

`--limit 10` smoke-tests on 10 recordings first (recommended before the
full ~455-recording run). See the script's own docstring for all flags
(`--skip-linguistic-semantic`, `--feature-cache`, `--models`).

> **Current status:** the participant-level cross-validation pipeline
> (feature loading → leakage-safe fold-wise preprocessing → XGBoost/
> LightGBM/Logistic Regression → evaluation → persistence) is implemented
> and tested (`src/models/cross_validation.py`,
> `tests/test_stage5_pipeline.py`) — verified with synthetic feature
> data only, since no real audio exists in this environment. Real
> DementiaNet numbers have NOT been produced anywhere in this repository;
> running the command above on your machine is what produces them.
> `train.py` at the repo root remains the original Stage 2 scaffold
> placeholder — `scripts/run_stage5_training.py` is the real Stage 5
> entry point.

## 22. Evaluation

Produced automatically by `scripts/run_stage5_training.py`: per-fold and
aggregate (mean ± std) accuracy/precision/recall/specificity/F1/ROC-AUC/
PR-AUC/confusion matrices to `outputs/metrics/stage5_cv_results.json`,
plus confusion-matrix/ROC/PR plots to `outputs/figures/`. Metric
definitions and the "never fabricate a metric that isn't mathematically
defined" rule (e.g. ROC-AUC on a single-class fold) are in
`src/models/evaluate.py`.

## 23. SHAP

Basic per-fold/per-prediction SHAP feature importance is implemented as
part of Stage 5 (`src/models/cross_validation.py`'s
`run_cross_validation()`, and `src/inference/predict.py` for a single
new recording). Cross-fold **stability** analysis (Novelty 3 — do
attributions agree across folds?) is implemented separately in Stage 6:

```powershell
python -c "from src.explainability import explanation_stability as es; import yaml, pandas as pd; config = yaml.safe_load(open('config/config.yaml')); table = pd.read_csv('data/interim/stage5_feature_table.csv'); rankings = es.run_stability_analysis(table, config); metrics = es.compute_stability_metrics(rankings); es.plot_stability_figures(rankings, metrics, 'outputs/figures'); print(metrics)"
```

(Run `scripts\run_stage5_training.py` at least once first, so
`data/interim/stage5_feature_table.csv` exists.) Tested with synthetic
data (`tests/test_explanation_stability.py`) — not yet run on real
DementiaNet features.

## 24. Explanation Stability

See §23 above — implemented in `src/explainability/explanation_stability.py`.

## 25. Ablation Study

Implemented (`src/experiments/ablation.py`), tested with synthetic data
(`tests/test_ablation.py`). Runs the SAME participant-level CV protocol
once per feature-group combination (acoustic-only, linguistic-only,
semantic-only, temporal-only, linguistic+semantic, acoustic+temporal,
all-features), using XGBoost only (isolating the feature-group effect
from model choice):

```powershell
python -c "from src.experiments import ablation; import yaml, pandas as pd; config = yaml.safe_load(open('config/config.yaml')); table = pd.read_csv('data/interim/stage5_feature_table.csv'); results = ablation.run_ablation_study(table, config); ablation.plot_ablation_comparison(results, 'outputs/figures/ablation_comparison.png'); print(results)"
```

A combination whose feature group(s) are entirely unavailable (e.g.
semantic-only, if sentence-transformers isn't installed) is correctly
**skipped and reported as skipped**, never silently trained on
all-imputed-median placeholder values.

## 26. Streamlit

```powershell
streamlit run app.py
```

> **Current status:** scaffolded placeholder page only (Stage 2). A
> minimal CLI inference interface (`scripts/predict_single_file.py`, see
> §21b below) is implemented instead for Stage 6, per project scope —
> full Streamlit pages (upload, analysis, prediction, explainability,
> model performance, report) remain Stage 7 work.

## 21b. Real-Time Single-File Inference (Stage 6)

Requires Stage 5 training to have been run first (produces the model/
pipeline/feature-list artifacts in `models/`):

```powershell
python scripts\predict_single_file.py --audio path\to\recording.wav
python scripts\predict_single_file.py --audio path\to\recording.wav --model logistic_regression
```

Prints predicted class, probability, which feature groups were actually
used (honestly reflecting whether Whisper/spaCy/sentence-transformers
were available), the top SHAP-contributing features for that one
prediction, and the research-prototype disclaimer (`src/inference/predict.py`).
Tested end-to-end with a real trained model + synthetic audio
(`tests/test_inference.py`) — this is genuinely runnable code, not a
stub, but has not been exercised on a real recording in this environment.

## 26b. PROCESS-2 External Validation (Stage 6)

Interface implemented and tested with synthetic data
(`src/data/process2_loader.py`, `tests/test_process2_loader.py`) — **not
yet run against real PROCESS-2 files** (not reachable/uploaded in this
environment). See `docs/process2_integration.md` for the exact local
steps and the assumed manifest schema, which must be verified against
the real PROCESS-2 export before trusting it.

## 27. PDF Report

Pending — Stage 7 (`src/utils/report_generator.py`).

## 28. Troubleshooting

- **`ModuleNotFoundError` for `src`**: run scripts from the project root, or
  `pip install -e .` once a `pyproject.toml`/`setup.py` is added (not yet
  present in this Stage 2 scaffold — add if you want an installable
  package).
- **numpy/numba conflicts** when installing SHAP or librosa: see the
  version-pinning note at the top of `requirements.txt`.
- **spaCy model not found**: run `python -m spacy download en_core_web_sm`
  after installing requirements — it's a separate download, not a pip
  dependency.
- **CUDA not found / GPU warnings**: expected and harmless — this project is
  designed to run entirely on CPU; GPU is optional and never assumed.

## 29. Ethical Considerations

See `docs/research_methodology.md` §15.

## 30. Limitations

See `docs/dataset.md` §"Documented Limitations" and
`docs/research_methodology.md` §14 (pipeline-level limitations to be added
as encountered).

## 31. Future Work

See `docs/research_methodology.md` §17.

## 32. Medical Disclaimer

> NeuroWatch AI is a research prototype for preliminary cognitive-decline
> screening based on speech characteristics. It is not a medical diagnostic
> system and should not replace evaluation by a qualified healthcare
> professional.

## 33. Project Status (what actually exists right now — Stage 4 audited and completed)

> **Correction to an inherited claim:** an earlier working note (from a
> prior session whose sandbox failed before it could save its output)
> described this project as already containing "substantial Stage-4-looking
> implementation" of preprocessing, transcription, and all four feature
> extractors. On independent inspection of the actual code in this
> repository at the start of Stage 4, that was **not accurate** — every one
> of those modules was a Stage 2 scaffold stub that only raised
> `NotImplementedError`, and the test suite stood at 13 passed / 4 skipped
> (17 total), not "52 passed, 1 skipped" as previously reported. This
> section describes the verified, current state after Stage 4 work was
> actually done and tested — not the inherited claim.

**Implemented and working:**
- Full folder scaffold, `.gitignore`, `LICENSE`, `requirements.txt`.
- `config/config.yaml` — canonical configuration, including the verified
  dementia-tab schema, finalized label mapping (with an explicit
  `exclude_original_condition_as_feature` guard), and the audited
  evaluation-protocol decision.
- `src/utils/config_loader.py`, `logging_utils.py`, `path_utils.py` — fully
  implemented (Stage 2).
- `src/data/dataset_loader.py`, `src/data/dataset_validator.py` — fully
  implemented and **audit-corrected**: explicit `participant_id` /
  `speaker_id` / `sample_id` distinction, explicit
  VERIFIED/ASSUMED/UNAVAILABLE/PROVISIONAL fact classification, and new
  audio-quality checks (empty files, invalid WAV headers, byte-identical
  duplicate content).
- `src/data/splitting.py` — **new module** added during the audit:
  StratifiedGroupKFold participant-level evaluation-fold assignment, with
  its own leakage check.
- `tests/test_dataset.py` — 13 real tests (was 8), all passing, covering
  the original dataset logic plus the audit's new checks (empty/invalid/
  duplicate audio, explicit fact classification, fold-leakage detection,
  and a data-integrity guard against participant/label collisions).
- `data/raw/dementia_metadata_verified.csv` — real metadata (84 people, 146
  URLs, 68/14/2 provenance split — re-verified correct during the audit).
- `scripts/download_audio.py`, `scripts/scan_control_audio.py` (extended
  during the audit with invalid/duplicate/empty-file and "suspicious
  structure" detection).
- `docs/dataset.md`, `docs/architecture.md`, `docs/research_methodology.md`
  — updated with the full Stage 3 audit findings and the evaluation-
  protocol justification.

**Implemented and tested in Stage 4 (this round):**
- `src/data/preprocessing.py` — real audio load/validate/normalize
  (librosa/soundfile): resampling, mono mixdown, peak normalization,
  explicit `AudioLoadError` for missing/empty/silent/too-short/too-long
  files, raw audio preserved. Plus an **unfitted** sklearn
  imputer+scaler `Pipeline` — callers must `.fit()` on the training fold
  only (never `.fit_transform()` on the whole dataset).
- `src/features/acoustic_features.py` — MFCCs (13 coefficients),
  pitch/F0 (pyin), RMS energy, zero-crossing rate, spectral
  centroid/bandwidth/rolloff/contrast, voiced fraction; 105 features,
  mean/std/min/max aggregated. Confound caveat (heterogeneous YouTube
  recording conditions) preserved from the Stage 2 scaffold docstring.
- `src/features/temporal_features.py` — pause/speech-timing features from
  either Whisper segment timestamps (preferred) or an energy-threshold
  fallback; engineering vs. clinical threshold distinction preserved and
  documented.
- `src/features/linguistic_features.py` — real spaCy (`en_core_web_sm`)
  based extraction: word/sentence counts, TTR, avg word/sentence length,
  POS ratios (noun/verb/adj/adv/pronoun/function-word), filler-word and
  repeated-word ratios. Empty/whitespace-only transcripts handled via an
  explicit `is_empty_transcript` flag rather than silent NaN/zero
  ambiguity.
- `src/features/semantic_features.py` — sentence-embedding coherence
  features (consecutive-sentence similarity, embedding variance), with
  the leakage-safe fit/transform split required by Section 14: an
  optional PCA reducer is fit via `fit_semantic_reducer()` on
  training-fold embeddings ONLY, and applied to any fold via
  `transform_semantic_reducer()` (never re-fit). **Model loading itself
  (`load_sentence_transformer()`) could not be executed in this sandbox —
  see "Verified environment constraint" below — but the feature-math
  functions are implemented and unit-tested against precomputed/fake
  embeddings.**
- `src/speech/transcription.py` — Whisper loading/transcription wrapper
  with typed error handling (`TranscriptionError`), explicit
  `TranscriptionResult` (never conflates "empty transcript" with
  "failed"), fp16 forced off on CPU. **Also could not be executed
  end-to-end in this sandbox** — see below — but is implemented against
  the real `openai-whisper` API and unit-tested with a mocked model.
- `src/features/feature_fusion.py` — assembles the four feature groups
  into one deterministically-ordered table; enforces that `sample_id` and
  `participant_id` are present and unique; `get_feature_matrix()` is the
  single choke point that excludes `sample_id`/`participant_id`/`label`/
  `original_condition`/`source_group` from the model-facing feature
  matrix; `save_feature_schema()` writes `models/feature_names.json`.
- `tests/test_audio.py` (11 tests), `tests/test_features.py` (29 tests),
  `tests/test_pipeline.py` (1 end-to-end synthetic smoke test) — all
  replacing the previous `pytest.mark.skip` placeholders with real tests
  against synthetic WAV fixtures and hand-written transcripts.

**Verified environment constraint (reproduced twice, not assumed):**
PyPI's `torch` wheel for this platform declares a full set of NVIDIA CUDA
shared-library packages as hard dependencies, even for CPU-only use. That
combined install exceeded this sandbox's available disk quota
(`OSError: [Errno 28] No space left on device`) on two separate attempts,
even after purging the pip cache. This blocks `openai-whisper` and
`sentence-transformers` (both depend on torch) from running in **this**
sandbox specifically — it is not a network restriction and not a code
defect. `spaCy` was unaffected (no torch dependency) and its English model
downloaded and ran normally via a GitHub release (allowed by this
sandbox's network policy). In a normal development machine with a few GB
of free disk, `pip install torch openai-whisper sentence-transformers`
is expected to work as usual — this note describes THIS sandbox's
constraint, not a property of the library or the project's code.

**Deliberately NOT implemented yet:**
- `src/models/*`, `src/explainability/*`, `src/experiments/*`, full
  `app.py`/`predict.py`/report generator (Stages 5-7) — per the explicit
  instruction not to move into model evaluation before the full dataset
  (real audio, verified control-group schema) is available.

**Genuine, unresolved blocker (not solvable automatically):**
The no-dementia Google Sheet tab remains unreadable by this project's
tools — **two independent fetch attempts** (different HTML extraction
modes) both returned only the default "dementia" tab. This is not
currently blocking the pipeline (the control group works from local WAV
files instead), but `control_group_participant_identity` stays classified
as ASSUMED, not VERIFIED, until you can share the tab's actual content —
see docs/dataset.md "Stage 3 AUDIT" for exactly what to provide.

**No real audio is present in this repository** (`data/raw/` contains only
the metadata CSV — see `data/README.md`), so no feature-extraction or
transcription run in this stage used real DementiaNet recordings. All
Stage 4 testing used synthetic sine-wave WAV fixtures generated on the fly
inside `tests/`, which are not written anywhere outside pytest's temporary
directories and are not part of this repository's committed data.

**Results policy:** unchanged — no accuracy/F1/ROC-AUC/etc. numbers appear
anywhere until produced by actually running the pipeline on real audio.

**STATUS: Stage 4 (speech preprocessing + feature pipeline) is complete
and tested, with the two environment-blocked components
(`transcription.py` model loading, `semantic_features.py` model loading)
implemented but unexecuted pending torch/sentence-transformers
availability.**

---

## 34. Project Status — Stage 5 & 6 (implementation-complete, synthetic-tested; real numbers require local execution)

**What "complete" means here, precisely:** every module below is real,
runnable code — not a stub, not a plan — and every one has passing
automated tests. Every test uses synthetic feature data or synthetic
audio, generated in `tests/` at test-run time and never committed to the
repository, because **no real DementiaNet audio exists in this
environment** (see §33's dataset note — the ~4.2GB audio was
deliberately never uploaded here). This means: the CODE is genuinely
finished and verified to work correctly; the real-world MODEL
PERFORMANCE NUMBERS do not exist anywhere in this repository and can only
be produced by running `scripts/run_stage5_training.py` on your own
machine against the real audio.

**Stage 5 — participant-level CV model training (implemented, tested):**
- `src/models/train_xgboost.py`, `train_lightgbm.py`,
  `train_logistic_regression.py` — real training wrappers, class-imbalance
  handled via `scale_pos_weight`/`class_weight` computed per-fold (never
  from the full dataset).
- `src/models/evaluate.py` — accuracy/precision/recall/specificity/F1/
  ROC-AUC/PR-AUC/confusion matrix/ROC/PR plots. ROC-AUC/PR-AUC are
  reported as `None` (never a fabricated number) when a test fold has
  only one class present, since AUC is undefined there.
- `src/models/cross_validation.py` — the orchestration layer: assigns
  participant-grouped folds once (`src.data.splitting.assign_cv_folds`),
  re-verifies zero participant overlap at the point of use (raises
  `AssertionError` if violated — not just trusts the assignment), fits
  preprocessing **only on each fold's training rows**, trains all
  requested models, computes per-fold SHAP (or built-in) feature
  importance, aggregates mean±std across folds. Also provides
  `train_final_models()`/`save_final_models()` — a SEPARATE all-data fit
  for the deployable artifact, since CV exists only to produce an
  unbiased performance estimate.
- `scripts/run_stage5_training.py` — the real entry point you run
  locally: resolves each manifest row's audio via `--audio-root` +
  `relative_path`, runs the actual Stage 4 feature pipeline (acoustic +
  temporal always; linguistic/semantic only if spaCy/Whisper/
  sentence-transformers are actually importable **in your environment,
  checked at runtime, never assumed**), fuses features, runs CV, fits and
  saves final models. Supports `--limit` for a fast smoke test and
  `--feature-cache` to avoid re-extracting on repeated runs.
- **A real bug was found and fixed during this stage:** scikit-learn's
  `SimpleImputer` silently DROPS columns that are 100% missing values
  unless `keep_empty_features=True` is set. Since linguistic/semantic
  features are currently 100% NaN in this environment (Whisper/
  sentence-transformers unavailable — see §33), this would have silently
  misaligned every downstream feature-name-indexed array the moment a
  full feature group was missing. Fixed in
  `src/data/preprocessing.build_preprocessing_pipeline()`, with a
  regression test (`test_build_preprocessing_pipeline_preserves_columns_when_one_is_entirely_nan`
  in `tests/test_audio.py`).
- Tests: `tests/test_stage5_pipeline.py` (16 tests) — leakage-injection
  test (verifies `run_cross_validation` actually raises if fold isolation
  is broken, not just trusts it), fit-per-fold-only verification, metric
  arithmetic checked against hand-computed confusion matrices, model
  persistence round-trip, reproducibility with fixed seeds.

**Stage 6 — explainability, ablation, PROCESS-2, real-time inference
(implemented, tested; scoped per explicit "do not fabricate" instruction):**
- `src/inference/predict.py` + `scripts/predict_single_file.py` — real
  end-to-end single-recording inference: preprocessing → feature
  extraction → alignment against the exact training-time feature list →
  trained model → probability + `dementia_pattern`/`no_dementia_pattern`
  classification → per-prediction SHAP explanation → a fixed research-
  prototype disclaimer attached to every result. Tested end-to-end with a
  genuinely trained model and synthetic audio
  (`tests/test_inference.py`, 5 tests) — including a test that invalid
  (silent) audio correctly RAISES rather than silently producing a
  prediction.
- `src/experiments/ablation.py` — re-runs the same CV protocol per
  feature-group combination (acoustic/linguistic/semantic/temporal-only,
  plus combinations). A combination whose feature group is 100%
  unavailable is explicitly **skipped and reported as skipped**, never
  trained on all-imputed placeholder values and reported as if it were a
  real result. Tested with synthetic data including a deliberately
  all-NaN group (`tests/test_ablation.py`, 5 tests).
- `src/explainability/explanation_stability.py` — Novelty 3: cross-fold
  SHAP ranking agreement (mean pairwise Spearman correlation, top-K
  Jaccard overlap). Tested against hand-built perfect-agreement and
  perfect-disagreement cases to confirm the metric arithmetic itself is
  correct, not just "runs without crashing"
  (`tests/test_explanation_stability.py`, 5 tests).
- `src/data/process2_loader.py` + `docs/process2_integration.md` — the
  PROCESS-2 external-validation adapter. **This is the one Stage 6
  component built against an ASSUMED schema**, since real PROCESS-2 files
  are not reachable from this sandbox (Hugging Face is not on the network
  allowlist) and none were uploaded. Tested with synthetic
  PROCESS-2-shaped data (`tests/test_process2_loader.py`, 7 tests). See
  the linked doc for exactly what must be verified against the real
  PROCESS-2 export before trusting this adapter, and the explicit
  guarantee that it evaluates once (no re-fitting, no CV) and never
  merges PROCESS-2 into DementiaNet training data.
- `src/explainability/shap_analysis.py` — **still a Stage-6-pending
  stub** (`NotImplementedError`). Basic SHAP feature importance is
  already provided by `cross_validation.py` (per-fold/aggregate) and
  `predict.py` (per-prediction); this specific module was reserved in the
  original project plan for a more general SHAP API and was judged
  out-of-scope for this session to avoid an unnecessary duplicate SHAP
  entry point — the explainability requirement itself is met via the
  other two modules.

**Exact test suite result at the end of this stage: 120 passed, 1 skipped
(121 total)** — the sole skip is `test_models.py`'s original placeholder,
correctly still pending since it predates and is superseded by
`test_stage5_pipeline.py`'s real model tests (kept as-is rather than
deleted, to preserve history; see that file's own comment for why it was
never backfilled).

**What has genuinely NOT been done (do not infer otherwise):**
- No real DementiaNet features have been extracted (would require the
  real audio + `--audio-root` on your machine).
- No real cross-validation metrics exist for this dataset.
- No real SHAP/ablation/stability results exist for this dataset.
- No real PROCESS-2 validation has been run.
- No real audio has ever been passed through `scripts/predict_single_file.py`.
- Stage 7 (Streamlit UI, PDF report generator) remains unimplemented
  scaffolding, per explicit scope (Stage 6 was the ceiling for this
  session).

**STATUS: Stage 5 complete and tested (synthetic data). Stage 6
explainability/ablation/inference/PROCESS-2-interface complete and
tested (synthetic data), with PROCESS-2's schema explicitly flagged as
unverified against real data. Stage 7 (UI, PDF reporting) not started.**

## 24. Demo application and inference
Run the web application after installing requirements and generating Stage 5 model artifacts:

```powershell
streamlit run app.py
```

The application provides Home, Audio Screening, Model Performance, and About pages.
The Audio Screening page calls the real inference pipeline and can generate a PDF report.
For CLI inference:

```powershell
python predict.py --audio "D:\path\to\sample.wav" --report outputs\reports\screening_report.pdf
```

Stage 6 experiments can be run with:

```powershell
python scripts\run_stage6_experiments.py
```

The application refuses to invent a prediction if the trained model artifacts are missing.
