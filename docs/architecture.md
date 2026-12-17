# Architecture — NeuroWatch AI

## System Overview

NeuroWatch AI is a multi-domain speech-feature-fusion pipeline for
explainable, research-only cognitive-decline screening. This document
describes the intended architecture; component implementation status is
tracked per-module (each source file's docstring states its stage).

## Data Flow (training pipeline)

```mermaid
flowchart TD
    A[DementiaNet metadata: Google Sheet export] --> B[Dataset loader + validator]
    B --> C[Audio download: yt-dlp]
    C --> D[Audio preprocessing: resample/mono/normalize/validate]
    D --> E[Whisper ASR transcription]
    E --> F1[Linguistic features: spaCy]
    E --> F2[Semantic features: Sentence-Transformers]
    D --> F3[Acoustic features: Librosa]
    D --> F4[Temporal features: pause detection]
    E --> F4
    F1 --> G[Feature fusion: unified table]
    F2 --> G
    F3 --> G
    F4 --> G
    G --> H[Participant-level train/valid/test split]
    H --> I[Preprocessing pipeline: impute/scale/PCA — fit on train fold only]
    I --> J1[XGBoost — primary model]
    I --> J2[LightGBM — comparison model]
    J1 --> K[Evaluation: accuracy/precision/recall/F1/ROC-AUC/...]
    J2 --> K
    J1 --> L[SHAP: global + instance explanations]
    J1 --> M[Explanation stability: K-fold SHAP ranking consistency]
    G --> N[Feature-group ablation study]
    K --> O[Model comparison report]
```

## Data Flow (inference pipeline)

```mermaid
flowchart TD
    A[User-uploaded audio] --> B[Audio validation]
    B --> C[Audio preprocessing]
    C --> D[Whisper transcription]
    D --> E1[Linguistic features]
    D --> E2[Semantic features]
    C --> E3[Acoustic features]
    C --> E4[Temporal features]
    D --> E4
    E1 --> F[Feature ordering: models/feature_names.json]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[Saved preprocessing pipeline: models/preprocessing_pipeline.pkl]
    G --> H[Saved XGBoost model: models/xgboost_model.pkl]
    H --> I[Prediction + probability]
    H --> J[SHAP instance explanation]
    I --> K[Structured result object]
    J --> K
    K --> L1[Streamlit dashboard]
    K --> L2[PDF screening report]
```

## Component Responsibilities

| Component | Module(s) | Responsibility |
|---|---|---|
| Dataset layer | `src/data/*` | Load, validate, and prepare the DementiaNet metadata + audio references. Implemented (Stage 3), audited. |
| Speech layer | `src/speech/transcription.py` | Whisper ASR only — never used as a classifier. Implemented (Stage 4) against the real API; NOT executable in the current dev sandbox (torch install fails on disk quota — see README §19). |
| Feature layer | `src/features/*` | Four independent feature-domain extractors + fusion into one deterministic table. Implemented and tested (Stage 4); acoustic/temporal/linguistic/fusion fully verified, semantic feature MATH verified — semantic model loading blocked by the same torch constraint as the speech layer. |
| Modeling layer | `src/models/*` | XGBoost (primary), LightGBM (comparison), Logistic Regression (interpretable baseline) — trained via `cross_validation.py`'s participant-grouped, leakage-safe fold loop. Implemented and tested (Stage 5) with synthetic feature data; real DementiaNet numbers require local execution — see README §21. |
| Explainability layer | `src/explainability/*` | Per-fold/per-prediction SHAP importance (via `models/cross_validation.py` and `inference/predict.py`) plus cross-fold explanation-STABILITY analysis (`explanation_stability.py`, Novelty 3). Implemented and tested (Stage 6, synthetic data). `shap_analysis.py` remains an intentionally-unimplemented stub (see README §34). |
| Experiments layer | `src/experiments/*` | Feature-group ablation (`ablation.py`, Novelty 4) — re-runs the CV protocol per feature-group combination, correctly skipping combinations whose dependency is unavailable rather than fabricating a result. Implemented and tested (Stage 6, synthetic data). `model_comparison.py` remains pending. |
| Inference layer | `src/inference/predict.py`, `scripts/predict_single_file.py` | Real-time single-recording inference: preprocessing → features → trained model → probability + screening classification → SHAP explanation → fixed research-prototype disclaimer. Implemented and tested (Stage 6, synthetic audio + a genuinely trained model). |
| External validation | `src/data/process2_loader.py` | PROCESS-2/CognoSpeak adapter — one-shot evaluation of an already-trained model, never merged into training/CV. Implemented against an ASSUMED schema (unverified against real PROCESS-2 files — see `docs/process2_integration.md`), tested with synthetic data. |
| Application layer | `app.py`, `src/utils/report_generator.py` | Streamlit UI, PDF report — Pending Stage 7 (a CLI inference interface exists instead for Stage 6 — see Inference layer above). |
| Utilities | `src/utils/config_loader.py`, `logging_utils.py`, `path_utils.py` | **Fully implemented as of Stage 2.** Central, platform-independent config/logging/path handling used by every other module. |

## Design Principles Enforced by This Architecture

1. **No dataset assumptions baked into code.** `config/config.yaml ->
   dataset.column_mapping` is the single injection point for the verified
   schema; nothing else references column names directly.
2. **Leakage prevention by construction.** `participant_group_key: "name"`
   is defined centrally in config and is the only key any splitting logic
   is allowed to group by.
3. **Train-fold-only fitting.** Any learned transform (scaler, imputer, PCA,
   SMOTE) must be fit inside the training fold only — enforced by keeping
   `preprocessing.build_preprocessing_pipeline()` fit/transform separate
   rather than offering a single fit_transform-everything convenience call.
4. **Single feature schema source of truth.** `models/feature_names.json`
   (written by `feature_fusion.save_feature_schema()`) is read by both
   `train.py` and `predict.py` so they can never silently drift apart.
5. **No fabricated results anywhere in the pipeline.** Every module that
   isn't implemented yet raises `NotImplementedError` rather than returning
   plausible-looking fake numbers.
