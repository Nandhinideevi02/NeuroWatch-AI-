# Experiments — NeuroWatch AI

All four experiments below share the same participant-level, leakage-safe
split (grouped by `name`, honoring the dataset's own `datasplit` column
unless documented otherwise — see `docs/research_methodology.md` §13) and
the same preprocessing methodology (fit on training fold only). **No results
appear in this document until the corresponding experiment has actually been
run** — see each module's docstring for current implementation status.

## Experiment A — XGBoost vs. LightGBM vs. Logistic Regression

- **Modules:** `src/models/train_xgboost.py`, `src/models/train_lightgbm.py`,
  `src/models/train_logistic_regression.py`, `src/models/cross_validation.py`
- **Status:** IMPLEMENTED AND TESTED (Stage 5) with synthetic feature data
  only. **No real DementiaNet result exists anywhere in this repository.**
  Run `scripts/run_stage5_training.py` against the real audio to produce
  one — see README.md §21.
- **Metrics reported:** Accuracy, Precision, Recall/Sensitivity,
  Specificity, F1, ROC-AUC, PR-AUC, confusion matrix — per fold and
  aggregated (mean ± std) via `src/models/evaluate.py`. A metric that is
  mathematically undefined for a given fold (e.g. ROC-AUC when a test
  fold has only one class present) is reported as `None`, never a
  fabricated placeholder.
- **Conclusion policy:** the better-performing model is determined solely
  by the actual numbers obtained — neither model is assumed superior in
  advance. `src/experiments/model_comparison.py` (a dedicated
  side-by-side report generator) remains PENDING; the three models' CV
  results are currently compared by reading `outputs/metrics/stage5_cv_results.json`
  directly.

## Experiment B — Feature-Group Ablation

- **Module:** `src/experiments/ablation.py`
- **Status:** IMPLEMENTED AND TESTED (Stage 6) with synthetic feature
  data (`tests/test_ablation.py`, including a deliberately-all-missing
  feature group to verify it is skipped rather than fabricated). No real
  DementiaNet ablation result exists yet.
- **Combinations run:** Acoustic-only, Linguistic-only, Semantic-only,
  Temporal-only, Linguistic+Semantic, Acoustic+Temporal, All-features (see
  `ablation.FEATURE_GROUP_COMBINATIONS`) — each using the same
  participant-level CV protocol and XGBoost as the single model (isolating
  the feature-group effect from model choice).
- **Research question:** does integrating multiple speech-information
  domains improve prediction compared with individual feature groups, on
  this specific dataset?
- **Missing-dependency handling:** a combination whose feature group(s)
  are 100% NaN (e.g. semantic-only, while sentence-transformers/Whisper
  remain unavailable in this environment — see docs/dataset.md) is
  explicitly marked `skipped=True` with a `skip_reason`, not silently
  trained on all-imputed-median values and reported as real.
- **Output:** `outputs/metrics/ablation_results.csv`,
  `outputs/figures/ablation_comparison.png`.

## Experiment C — SHAP Explanation Stability

- **Module:** `src/explainability/explanation_stability.py`
- **Status:** IMPLEMENTED AND TESTED (Stage 6). Metric arithmetic verified
  against hand-built perfect-agreement (Spearman ≈ 1.0) and
  perfect-disagreement (Spearman ≈ -1.0) synthetic cases
  (`tests/test_explanation_stability.py`) — not yet run on real
  DementiaNet features.
- **Method:** K-fold (participant-grouped) XGBoost training, SHAP value
  computation per fold, feature-ranking comparison via mean pairwise
  Spearman correlation, top-10 Jaccard overlap, and per-feature mean/std/
  coefficient-of-variation across folds.
- **Output:** `outputs/metrics/explanation_stability_fold_rankings.csv`
  and `outputs/figures/explanation_stability_top_features.png` /
  `explanation_stability_correlation_heatmap.png`.
- **Interpretation guardrail (fixed methodological commitment):** a high
  stability score indicates consistent feature-attribution *patterns*
  across folds — it is not evidence of clinical validity.

## Experiment D — Full Fused Model (end-to-end)

- **Modules:** `scripts/run_stage5_training.py` end to end (preprocessing
  → acoustic/temporal/linguistic/semantic feature extraction → fusion →
  participant-grouped CV → final model persistence).
- **Status:** IMPLEMENTED AND TESTED (Stage 5, `tests/test_stage5_pipeline.py`'s
  end-to-end synthetic smoke test). Linguistic/semantic features will be
  NaN-filled (and thus contribute no signal, per the ablation module's
  handling) unless you have installed spaCy's model / Whisper+torch /
  sentence-transformers+torch locally — see README.md §19 for the
  verified torch/CUDA disk-space constraint that blocks this in the
  project's own development sandbox specifically.
- **Purpose:** the primary deliverable model — all four feature domains
  fused where available, XGBoost as primary classifier, evaluated and
  explained per the above experiments.

## Experiment E — PROCESS-2 External Validation

- **Module:** `src/data/process2_loader.py`
- **Status:** INTERFACE IMPLEMENTED AND TESTED (Stage 6) against an
  ASSUMED manifest schema, using synthetic PROCESS-2-shaped data
  (`tests/test_process2_loader.py`). **Not yet run against real PROCESS-2
  files** — see `docs/process2_integration.md` for the exact local steps
  and the schema-verification warning.
- **Method:** one-shot evaluation (no re-fitting, no cross-validation) of
  an already-trained DementiaNet model against PROCESS-2 features
  extracted through the identical `src.features` pipeline.
- **Reporting policy:** PROCESS-2 results are always reported separately
  from DementiaNet CV metrics — never averaged or blended together.

## Reporting Policy

Every metric, plot, and conclusion in this document will be generated from
an actual run of the pipeline against the actual downloaded/processed
DementiaNet data. Until that happens, this file intentionally contains no
numbers.
