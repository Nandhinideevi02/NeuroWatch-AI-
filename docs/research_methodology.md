# Research Methodology — NeuroWatch AI

> This document is structured for direct reuse in Review-1, Review-2, the
> final report, and a research paper draft. Sections marked **[PENDING]**
> will be completed as the corresponding project stage is implemented and
> actual results exist — they are not filled with placeholder numbers.

## 1. Problem Statement

Alzheimer's and related dementias develop over years before diagnosis.
Speech — spontaneous, unscripted speech in particular — has been proposed in
prior literature as a low-cost, non-invasive signal for early cognitive
screening. This project investigates whether a multi-domain fusion of
linguistic, semantic, acoustic, and temporal speech features, combined with
gradient-boosted tree models and rigorous explainability analysis, can
support preliminary, research-level cognitive-decline screening.

## 2. Motivation

See `docs/dataset.md` and the DementiaNet README for the dataset author's
own motivation. This project's motivation is methodological: to combine
feature fusion with an honest, quantified assessment of explanation
reliability (Novelty 3), rather than presenting a single trained model with
an unqualified SHAP plot as proof of insight.

## 3. Research Gap

See Stage 1 analysis (`docs/dataset.md` background) — summarized: existing
work on this kind of dataset tends to use a single feature domain or an
uninterpretable end-to-end model; there's a gap for an interpretable,
fusion-based approach that also measures whether its own explanations are
stable, on a noisy, small, real-world-sourced dataset.

## 4. Objectives

1. Build a reproducible, leakage-safe pipeline from raw DementiaNet
   metadata to a trained, evaluated model.
2. Fuse four independent speech-feature domains.
3. Compare XGBoost vs. LightGBM under identical conditions.
4. Quantify SHAP explanation stability across folds (Novelty 3).
5. Quantify the actual contribution of feature fusion via ablation
   (Novelty 4).
6. Document every limitation honestly, including dataset-level confounds.

## 5. Dataset

Full detail in `docs/dataset.md`. Summary: DementiaNet, person-level,
YouTube-scraped, longitudinal, MIT-licensed repository with an as-yet
partially-verified schema (control tab pending as of this scaffold stage).

## 6. Preprocessing — **[PENDING Stage 4]**

To be documented once `src/data/preprocessing.py` and
`src/speech/transcription.py` are implemented: exact audio validation
rules, resampling parameters used, and how Whisper failures/edge cases were
actually handled in practice (not just as designed).

## 7. Feature Engineering — **[PENDING Stage 4]**

To be documented per domain (linguistic / semantic / acoustic / temporal)
once `src/features/*` are implemented, including the final, actual
`FEATURE_NAMES` list per module (currently empty placeholders — see each
module).

## 8. Modeling — **[PENDING Stage 5]**

To be documented once `src/models/train_xgboost.py` and
`train_lightgbm.py` are implemented: final hyperparameters actually used
(starting point in `config/config.yaml -> modeling`), and the actual
participant-level split sizes obtained from the real data.

## 9. Evaluation Methodology — **[PENDING Stage 5]**

To be documented with actual metrics once `src/models/evaluate.py` is
implemented and run. **No metric values will appear here until they have
actually been computed by running the pipeline** — per the project's
results policy.

## 10. Explainability (SHAP) — **[PENDING Stage 6]**

To be documented once `src/explainability/shap_analysis.py` is implemented
and run against the actual trained model.

## 11. Explanation Stability Analysis — **[PENDING Stage 6]**

To be documented once `src/explainability/explanation_stability.py`
produces `outputs/metrics/explanation_stability.csv`. Interpretation
guidance (already fixed as a methodological commitment, not a result):
a high stability score means the model's feature-attribution patterns were
relatively consistent across evaluated folds — it does **not** mean the
explanation is clinically valid.

## 12. Ablation Study — **[PENDING Stage 6]**

To be documented once `src/experiments/ablation.py` produces
`outputs/metrics/ablation_results.csv`.

## 13. Data-Leakage Prevention and Evaluation Protocol (revised — Stage 3 audit)

**Participant vs. recording.** The unit of leakage prevention is the
participant (`participant_id`); the unit of prediction is a recording
(`sample_id`). One participant may contribute multiple recordings (e.g. a
person with 3 YouTube clips across different time buckets). All recordings
from one participant are always kept in the same evaluation partition —
never split across train/valid/test as if they were independent people.

**Why the evaluation protocol changed from "honor the provided split" to
StratifiedGroupKFold.** Stage 3's initial implementation planned to honor
the dementia group's provided `datasplit` and construct a separate split
for the control group. A Stage 3 audit rejected this for two reasons:

1. The dementia group's official split and any freshly-constructed control
   split would be produced by two different, non-comparable processes.
   There is no way to verify the two splits have similar composition or
   difficulty, so any observed train/valid/test performance gap could
   simply reflect that mismatch rather than genuine model behavior.
2. The dementia group's provided **test** split has only **2 participants**
   (Robin Williams, Vampiro) — too small for a stable single-fold
   generalization estimate regardless of what happens with the control
   group.

**Adopted protocol:** `StratifiedGroupKFold` (scikit-learn) over the
**entire combined manifest** (dementia + control), grouped by
`participant_id`, stratified by the binary `label`, implemented in
`src/data/splitting.py::assign_cv_folds()`. This guarantees:
- No participant appears in more than one fold (enforced and unit-tested).
- Every fold has a comparable dementia/control ratio.
- A single, uniform, reproducible process governs the entire dataset, so
  there's no cross-group comparability problem.

The dementia group's original `datasplit` column is **preserved in the
manifest as descriptive provenance only** (e.g., "this recording's person
was originally assigned to the source dataset's train split") — it does
not define the partitions actually used for model evaluation.

**Status of the control group's split:** UNAVAILABLE (not ASSUMED, not
INVENTED) — the manifest marks control-group `datasplit` with the explicit
sentinel `"unavailable"` rather than silently leaving it blank or
fabricating one, per project results-integrity requirements. Grouping by
`participant_id` in `StratifiedGroupKFold` avoids the control group needing
its own split at all — folds are constructed fresh for everyone, using the
same process.

**Participant identity status:** dementia-group `participant_id` values are
VERIFIED (the sheet's `name` column). Control-group `participant_id` values
are ASSUMED (Drive subfolder names), not yet cross-checked against any
sheet-based ground truth because the no-dementia tab remains unreadable by
this project's tools (two independent fetch attempts confirmed this — see
docs/dataset.md). Every manifest row carries a `participant_id_status`
field recording this distinction, and `src/data/splitting.py` will raise an
error rather than silently proceed if any single `participant_id` is ever
found mapped to both labels (a sign of an identity collision between
groups).

**Longitudinal analysis feasibility:** UNAVAILABLE for the control group
(no temporal metadata of any kind). PROVISIONAL at best for the dementia
group — the "time bucket" columns are defined relative to a self-reported
`first_symptoms` year of unknown clinical precision (a public/biographical
estimate, not a clinical diagnosis date), so any before/after-symptom
comparison should be treated as exploratory, not a validated longitudinal
design.

## 14. Limitations

See `docs/dataset.md` "Documented Limitations" for the dataset-level list.
Pipeline-level limitations (CPU-only Whisper accuracy trade-offs, small
sample size limiting statistical power, etc.) will be added here as they
are actually encountered during Stages 3-7.

## 15. Ethics

- No clinical diagnostic claims are made anywhere in this project (UI, PDF
  report, documentation) — see the disclaimer in `config/config.yaml ->
  project.disclaimer`, surfaced via `src.utils.config_loader.get_disclaimer()`.
- Subjects in the training data are real, named public figures whose speech
  was scraped from YouTube without their direct consent to this specific
  research use — this is inherited from the dataset's own construction and
  is disclosed here rather than hidden.
- No raw audio is redistributed in this repository.
- SHAP explanations are described strictly as "contributed to the model's
  prediction," never as a claim about what caused a medical condition.

## 16. Novelty (see also Stage 1 analysis)

1. Multi-domain speech feature fusion into one framework.
2. Instance-level SHAP explainability with careful, non-causal wording.
3. Explanation stability analysis across CV folds.
4. Feature-group ablation to empirically test the value of fusion.

## 17. Future Scope

- Extend to DementiaBank/ADReSS as an external validation set once their
  access terms are independently verified.
- Investigate whether the "dementia type" multi-label structure supports a
  meaningful multi-class formulation once real per-subtype sample counts
  are known.
