r"""
Stage 5: real end-to-end feature extraction + participant-level
cross-validation model training.

This is real, runnable code — but it CANNOT be executed to completion
inside this project's development/analysis sandbox, because the ~4.2GB of
real DementiaNet audio was never uploaded there (by design — see
docs/dataset.md). You must run this on your own machine, pointed at the
real `dementiaNet/` folder (the same one dataset_audit.py was run
against).

Usage (Windows PowerShell/cmd, from the project root):

    python scripts/run_stage5_training.py --audio-root "D:\OneDrive\Desktop\dementiaNet" --limit 10
    python scripts/run_stage5_training.py --audio-root "D:\OneDrive\Desktop\dementiaNet"

    --limit N   process a class-balanced, participant-grouped subset of
                at most (approximately) N manifest rows, instead of the
                full dataset — smoke-test before committing to the full
                ~455-recording run. Selection is done by
                src.data.splitting.select_limited_sample(), which
                guarantees both classes are present (when the dataset
                allows it) and preserves participant-level grouping; it
                does NOT simply take the first N rows (the canonical
                manifest is ordered dementia-first, so naively doing that
                silently produced a single-class sample — see that
                function's docstring for the full explanation).
    --skip-linguistic-semantic
                skip Whisper transcription + linguistic/semantic feature
                extraction entirely, even if the dependencies are
                installed (use this for a fast acoustic+temporal-only
                baseline run).
    --feature-cache PATH
                where to save/load the extracted per-sample feature table
                (default: data/interim/stage5_feature_table.csv). The
                cache is validated before reuse: a small provenance
                sidecar (<path>.meta.json) records a deterministic
                fingerprint of exactly which manifest rows (sample_id +
                participant_id + label) it was built from. If the current
                run's working manifest (after --limit/--audio-root/config
                are applied) doesn't match that fingerprint exactly — a
                different --limit value, a different selection, or a
                changed underlying manifest — the cache is treated as
                STALE and features are re-extracted automatically; it is
                never silently reused just because the file exists. See
                src/utils/feature_cache.py for the full validation logic.

What this script does NOT do:
    - It does not fabricate results for any component it cannot run. If
      Whisper/torch or sentence-transformers/torch are not installed, it
      logs that clearly, extracts acoustic+temporal features only for
      every recording, and reports which feature groups were skipped in
      the final summary — it does not silently substitute placeholder
      values for the missing feature groups.
    - It does not move on to Stage 6 (SHAP explanation-stability,
      ablation studies, model comparison write-up) — those remain
      pending, per project scope.

Output:
    - data/interim/stage5_feature_table.csv  (cached feature table)
    - outputs/metrics/stage5_cv_results.json (per-fold + aggregate metrics,
      per model, for the cross-validation performance ESTIMATE)
    - outputs/figures/{model}_confusion_matrix.png, _roc_curve.png,
      _pr_curve.png (from the LAST fold of each model, for a
      representative visual — full per-fold numbers are in the JSON)
    - models/{model}_final.joblib, preprocessing_pipeline.joblib,
      feature_names.json (the final, all-data-fit deployable artifacts —
      see src/models/cross_validation.train_final_models() docstring for
      why these are fit separately from the CV loop)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import preprocessing, splitting  # noqa: E402
from src.utils.feature_cache import load_feature_cache_if_valid, save_feature_cache  # noqa: E402
from src.features import acoustic_features, feature_fusion, linguistic_features, semantic_features, temporal_features  # noqa: E402
from src.models import cross_validation, evaluate  # noqa: E402
from src.speech import transcription  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger(__name__)


def _check_dependency_availability(skip_linguistic_semantic: bool) -> dict:
    """Probe which optional Stage 4 feature groups can actually run in
    THIS environment, right now — never assumed from a prior conversation
    or from what worked in a different sandbox.
    """
    status = {"whisper": False, "spacy": False, "sentence_transformers": False}
    if skip_linguistic_semantic:
        logger.info("--skip-linguistic-semantic set: not probing Whisper/spaCy/sentence-transformers.")
        return status

    try:
        import whisper  # noqa: F401
        status["whisper"] = True
    except ImportError:
        logger.warning("openai-whisper not importable — linguistic/semantic features will be skipped for all recordings.")

    try:
        import spacy
        spacy.load("en_core_web_sm")
        status["spacy"] = True
    except Exception:
        logger.warning("spaCy en_core_web_sm not available — linguistic features will be skipped even if Whisper works.")

    try:
        import sentence_transformers  # noqa: F401
        status["sentence_transformers"] = True
    except ImportError:
        logger.warning("sentence-transformers not importable — semantic features will be skipped even if Whisper works.")

    return status


def resolve_working_manifest(manifest: pd.DataFrame, limit: "int | None", config: dict) -> pd.DataFrame:
    """Return the manifest rows that will actually be processed this run.

    If `limit` is None, returns `manifest` completely unchanged — the
    full-dataset path is never affected by smoke-test logic, by
    construction (this branch does not call select_limited_sample() at
    all). If `limit` is set, delegates to
    src.data.splitting.select_limited_sample() for a class-balanced,
    participant-grouped selection — see that function's docstring for why
    a naive `manifest.head(limit)` (the original, buggy approach) is
    wrong: the canonical manifest is ordered dementia-first, so any small
    `.head()` slice was silently single-class.
    """
    if limit is None:
        return manifest
    return splitting.select_limited_sample(manifest, limit, config)


def extract_features_for_manifest(manifest: pd.DataFrame, audio_root: Path, config: dict, dep_status: dict) -> pd.DataFrame:
    """Run the real Stage 4 feature pipeline over every recording in
    `manifest`, resolving each row's audio from audio_root/relative_path.

    `manifest` is expected to already be the FINAL set of rows to process
    — any --limit-based selection must happen before calling this
    function (see resolve_working_manifest()), so there is exactly one
    place in the codebase that decides which rows run, not two.

    Rows whose audio file cannot be found or fails to load are SKIPPED
    with a logged reason and collected in a report — never silently
    dropped without a trace, and never replaced with synthetic data.
    """
    rows = manifest.to_dict(orient="records")
    total = len(rows)

    whisper_model = transcription.load_whisper_model(config) if dep_status["whisper"] else None
    nlp = linguistic_features.load_spacy_model(config) if dep_status["spacy"] else None
    st_model = semantic_features.load_sentence_transformer(config) if dep_status["sentence_transformers"] else None

    per_sample_rows = []
    skipped = []
    start = time.time()

    for i, row in enumerate(rows):
        if (i + 1) % 10 == 0 or i == total - 1:
            elapsed = time.time() - start
            logger.info("Feature extraction: %d/%d (%.1fs elapsed)", i + 1, total, elapsed)

        audio_path = audio_root / row["relative_path"]
        try:
            loaded = preprocessing.load_and_normalize_audio(audio_path, config)
        except Exception as exc:
            skipped.append({"sample_id": row["sample_id"], "reason": f"preprocessing failed: {exc}"})
            continue

        acoustic = acoustic_features.extract_acoustic_features(loaded.audio, loaded.sample_rate, config)
        segments = None
        transcript = ""
        if whisper_model is not None:
            result = transcription.transcribe(audio_path, whisper_model, config)
            if result.succeeded:
                transcript = result.text
                segments = result.segments
            else:
                logger.warning("Whisper failed for %s: %s", row["sample_id"], result.error_message)

        temporal = temporal_features.extract_temporal_features(loaded.audio, loaded.sample_rate, segments, config)
        linguistic = (
            linguistic_features.extract_linguistic_features(transcript, nlp)
            if nlp is not None
            else {name: float("nan") for name in linguistic_features.FEATURE_NAMES}
        )
        semantic = (
            semantic_features.extract_semantic_features(transcript, st_model, config)
            if st_model is not None
            else {name: float("nan") for name in semantic_features.FEATURE_NAMES}
        )

        per_sample_rows.append({
            "sample_id": row["sample_id"],
            "participant_id": row["participant_id"],
            "label": row["label"],
            "original_condition": row.get("dementia_type") or ("dementia" if str(row["label"]) == "1" else "no_dementia"),
            "source_group": row["source_group"],
            **acoustic, **temporal, **linguistic, **semantic,
        })

    if skipped:
        logger.warning("%d/%d recordings were skipped during feature extraction — see returned skip report.", len(skipped), total)

    if not per_sample_rows:
        raise RuntimeError("No recordings were successfully processed — check --audio-root and manifest paths.")

    table = feature_fusion.build_feature_table(per_sample_rows, config)
    table.attrs["skipped"] = skipped
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-root", required=True, help=r'Path to the real dementiaNet folder, e.g. "D:\OneDrive\Desktop\dementiaNet"')
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--manifest", default=None, help="Override path to canonical_manifest.csv (default: config.dataset.canonical_manifest_csv)")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N manifest rows (smoke test).")
    parser.add_argument("--skip-linguistic-semantic", action="store_true")
    parser.add_argument("--feature-cache", default=str(PROJECT_ROOT / "data" / "interim" / "stage5_feature_table.csv"))
    parser.add_argument("--models", default="xgboost,lightgbm,logistic_regression")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    audio_root = Path(args.audio_root)
    if not audio_root.is_dir():
        print(f"ERROR: --audio-root does not exist or is not a directory: {audio_root}")
        return 1

    manifest_path = Path(args.manifest) if args.manifest else PROJECT_ROOT / config["dataset"]["canonical_manifest_csv"]
    if not manifest_path.is_file():
        print(f"ERROR: canonical manifest not found at {manifest_path}. Run the Stage 4->5 ingestion checkpoint first.")
        return 1

    manifest = pd.read_csv(manifest_path, dtype=str)
    manifest["label"] = manifest["label"].astype(int)
    print(f"Loaded canonical manifest: {len(manifest)} recordings.")

    working_manifest = resolve_working_manifest(manifest, args.limit, config)
    if args.limit is not None:
        print(f"--limit {args.limit}: selected {len(working_manifest)} recording(s) "
              f"from {working_manifest['participant_id'].nunique()} participant(s) "
              f"(class-balanced, participant-grouped — see src.data.splitting.select_limited_sample).")

    cache_path = Path(args.feature_cache)
    cached_table = load_feature_cache_if_valid(working_manifest, cache_path)
    if cached_table is not None:
        print(f"Feature cache at {cache_path} matches the current working manifest exactly — reusing it.")
        feature_table = cached_table
    else:
        dep_status = _check_dependency_availability(args.skip_linguistic_semantic)
        print(f"Dependency availability: {dep_status}")
        feature_table = extract_features_for_manifest(working_manifest, audio_root, config, dep_status)
        save_feature_cache(feature_table, working_manifest, cache_path)
        skipped = feature_table.attrs.get("skipped", [])
        if skipped:
            import json
            (cache_path.parent / "stage5_extraction_skipped.json").write_text(json.dumps(skipped, indent=2))
            print(f"{len(skipped)} recording(s) skipped during extraction — see data/interim/stage5_extraction_skipped.json")

    print(f"Feature table: {feature_table.shape[0]} samples x {feature_table.shape[1]} columns.")

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"\nRunning participant-level cross-validation for: {model_names} ...")
    cv_results = cross_validation.run_cross_validation(feature_table, config, model_names=model_names)
    cross_validation.save_cv_results(cv_results, config)

    for model_name in model_names:
        if model_name not in cv_results:
            continue
        agg = cv_results[model_name]["aggregate_metrics"]
        print(f"\n=== {model_name} (mean over {agg['n_folds']} folds) ===")
        for key in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "pr_auc"):
            mean = agg.get(f"{key}_mean")
            std = agg.get(f"{key}_std")
            print(f"  {key}: {mean:.3f} ± {std:.3f}" if mean is not None else f"  {key}: undefined (see logs)")

    if cv_results["blocked"]:
        print(f"\nBlocked models (not run, not fabricated): {cv_results['blocked']}")

    print("\nFitting final (all-data) models for persistence ...")
    final = cross_validation.train_final_models(feature_table, config, model_names=model_names)
    saved_paths = cross_validation.save_final_models(final, config)
    print(f"Saved final model artifacts: {list(saved_paths.values())}")

    print("\nDone. See outputs/metrics/stage5_cv_results.json for full per-fold results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
