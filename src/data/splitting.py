"""
Participant-level evaluation splitting — added during the Stage 3 audit.

WHY THIS MODULE EXISTS (see docs/dataset.md "Stage 3 Audit" and
docs/research_methodology.md §13 for the full reasoning):

The dementia group has a real, verified, person-level `datasplit`
(68 train / 14 valid / 2 test speakers). The control group has NO verified
split at all — the no-dementia Sheet tab that might define one is not
accessible to this project's tools (see dataset_loader.py module docstring).

Two options were considered for the final evaluation protocol:

    A. Preserve the dementia group's provided split AS-IS, and invent a
       fresh split for the control group to fill in the missing
       train/valid/test slots.
    B. Use a single, uniform, reproducible participant-grouped
       cross-validation scheme (StratifiedGroupKFold) across the ENTIRE
       combined dataset, and keep the dementia group's provided `datasplit`
       column only as descriptive provenance metadata (not discarded, just
       not used to define the evaluation partitions).

Option A was REJECTED. Silently combining a real, externally-defined split
for one class with an internally-invented split for the other class would
produce a train/valid/test partition whose two halves were constructed by
different, non-comparable processes — there is no way to know whether the
"invented" control split has similar difficulty/composition to the
"official" dementia split, so any reported train/valid/test performance
gap could reflect nothing more than that mismatch. Additionally, the
dementia group's provided TEST split has only 2 participants (Robin
Williams, Vampiro) — far too small for a stable single-fold generalization
estimate regardless of the control side.

Option B (StratifiedGroupKFold) was ADOPTED as the primary evaluation
protocol:
    - `participant_id` is the group key (never `sample_id`) — see
      dataset_loader.py's identity model. All recordings from one person
      stay in the same fold.
    - Stratified by the binary `label`, so each fold has a comparable
      dementia/control ratio.
    - A single, uniform process generates all folds for the ENTIRE
      combined dataset, so there is no cross-group comparability problem.
    - The dementia group's original `datasplit` is preserved in the
      manifest as descriptive provenance ONLY — e.g. for reporting "this
      person was originally assigned to the source dataset's test split"
      — but does not define which fold anything ends up in.

This is a design decision, not a neutral default — it is recorded here and
in docs/research_methodology.md precisely so it can be reviewed/challenged
rather than silently baked into training code later.

Public interface:
    assign_cv_folds(manifest, config) -> pandas.DataFrame
        Adds an integer `cv_fold` column (0..n_splits-1) to a copy of the
        manifest, assigned via StratifiedGroupKFold grouped by
        participant_id and stratified by label.
    summarize_folds(manifest_with_folds) -> pandas.DataFrame
        Per-fold participant/recording/label counts, for a sanity-check
        printout or report before any model training happens.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def select_limited_sample(manifest: pd.DataFrame, limit: int, config: dict) -> pd.DataFrame:
    """
    Select a small, participant-grouped subset of `manifest` for
    smoke-testing the Stage 5 pipeline on a handful of REAL recordings —
    added after a real bug: a naive `manifest.head(limit)` in
    scripts/run_stage5_training.py silently produced a single-class
    sample, because the canonical manifest is ordered dementia-first
    (see docs/dataset.md) — the first N rows for any N smaller than the
    dementia block (131 rows) are label=1 only, which XGBoost then
    correctly refuses to train on ("Invalid classes inferred ... Expected
    [0], got [1]"). This function fixes the SELECTION, not the model or
    the labels.

    Guarantees, whenever the full dataset makes them possible:
        - every label value present in the FULL `manifest` is present in
          the returned subset.
        - each label has at least config.modeling.cv_folds distinct
          participants in the subset, so assign_cv_folds() can run on the
          returned subset without hitting its own "too few participants
          in minority class" check — a "valid" smoke sample must be
          usable by the unchanged downstream CV code, not merely contain
          both classes in name only.
        - no participant's recordings are split across the
          included/excluded boundary — every recording belonging to a
          selected participant is included. Participant-level grouping is
          therefore preserved by construction, not just checked
          afterwards.
        - no row is duplicated and no label is altered — this function
          only selects a subset of existing rows.
        - the returned subset does not exceed `limit` rows UNLESS the
          minimum needed to satisfy the two guarantees above requires
          more (in which case the minimum viable sample is returned and a
          warning is logged — never silently truncated back down below
          the viable minimum, which would reintroduce the original bug).

    Which participants are chosen (beyond the minimum requirement) is
    randomized via config.project.random_seed, biased towards
    participants with fewer recordings first (to keep the sample small) —
    nothing about a specific folder/participant name is hard-coded, so
    this generalizes to any dataset with this manifest schema.

    Raises:
        ValueError: if the full manifest has fewer than 2 distinct label
            values (nothing to balance); or if some label present in the
            full manifest has fewer than config.modeling.cv_folds distinct
            participants IN THE FULL MANIFEST (not just in a candidate
            subset) — no choice of `limit` can fix that, since it is a
            property of the whole dataset for that label, not of the
            sample size.
    """
    n_splits = config.get("modeling", {}).get("cv_folds", 5)
    labels_present = sorted(manifest["label"].unique())

    if len(labels_present) < 2:
        raise ValueError(
            f"The full manifest has only {len(labels_present)} distinct label "
            f"value(s) ({labels_present}) — no selection of any size could "
            "include both classes. This is a property of the dataset itself, "
            "not of --limit."
        )

    random_state = config.get("project", {}).get("random_seed", 42)
    rng = np.random.default_rng(random_state)

    recordings_per_participant = manifest.groupby("participant_id").size()

    participants_by_label = {}
    for label in labels_present:
        pids = manifest.loc[manifest["label"] == label, "participant_id"].unique().tolist()
        if len(pids) < n_splits:
            raise ValueError(
                f"Label {label!r} has only {len(pids)} distinct participant(s) in "
                f"the FULL manifest, fewer than config.modeling.cv_folds={n_splits}. "
                "No --limit value can fix this for this label — either reduce "
                "config.modeling.cv_folds or this label genuinely does not have "
                "enough participants for the configured cross-validation."
            )
        pids_arr = np.array(pids)
        rng.shuffle(pids_arr)  # seeded, not hard-coding which participants are picked
        pids_sorted = sorted(pids_arr.tolist(), key=lambda pid: recordings_per_participant[pid])
        participants_by_label[label] = pids_sorted

    # Step 1: guarantee >= n_splits participants of EVERY label (the
    # smallest-recording-count ones first, to keep the sample compact).
    selected_pids: List[str] = []
    for label in labels_present:
        selected_pids.extend(participants_by_label[label][:n_splits])

    total_rows = int(recordings_per_participant[selected_pids].sum())

    if total_rows > limit:
        logger.warning(
            "select_limited_sample(): the minimum viable sample (>= %d "
            "participant(s) per label, to satisfy config.modeling.cv_folds=%d) "
            "requires %d recording(s), exceeding the requested --limit=%d. "
            "Returning the minimum viable sample rather than truncating it "
            "further, since truncating would break class presence or the "
            "CV fold requirement — the same failure mode this function exists "
            "to prevent.",
            n_splits, n_splits, total_rows, limit,
        )
    else:
        # Step 2: fill remaining budget with more participants, round-robin
        # across labels, without ever exceeding `limit` or splitting a
        # participant's recordings.
        remaining_by_label = {label: participants_by_label[label][n_splits:] for label in labels_present}
        progress = True
        while total_rows < limit and progress:
            progress = False
            for label in labels_present:
                candidates = remaining_by_label[label]
                if not candidates:
                    continue
                candidate = candidates[0]
                candidate_rows = int(recordings_per_participant[candidate])
                if total_rows + candidate_rows <= limit:
                    selected_pids.append(candidate)
                    total_rows += candidate_rows
                    remaining_by_label[label].pop(0)
                    progress = True
                if total_rows >= limit:
                    break

    selected = manifest[manifest["participant_id"].isin(selected_pids)].copy()
    logger.info(
        "select_limited_sample(): selected %d recording(s) from %d participant(s) "
        "for a --limit=%d smoke test. Participants per label: %s.",
        len(selected), len(selected_pids), limit,
        selected.groupby("label")["participant_id"].nunique().to_dict(),
    )
    return selected


def assign_cv_folds(manifest: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Assign a `cv_fold` column via StratifiedGroupKFold, grouped by
    participant_id, stratified by label.

    Raises:
        ImportError: if scikit-learn is not installed.
        ValueError: if any participant has inconsistent labels (would
            indicate a data error — a participant cannot be both dementia
            and control) or if there are too few participants of the
            minority class for the requested number of folds.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = config.get("modeling", {}).get("cv_folds", 5)
    random_state = config.get("project", {}).get("random_seed", 42)

    # Sanity check: a participant_id must map to exactly one label. If it
    # doesn't, something upstream is wrong (e.g. a name collision between
    # the dementia and control sources) and we must fail loudly rather than
    # let StratifiedGroupKFold silently do something undefined.
    label_per_participant = manifest.groupby("participant_id")["label"].nunique()
    inconsistent = label_per_participant[label_per_participant > 1]
    if len(inconsistent) > 0:
        raise ValueError(
            "The following participant_id values map to more than one "
            f"label — this indicates a data error, not a modeling choice: "
            f"{list(inconsistent.index)}. Likely cause: a name collision "
            "between the dementia and control sources. Resolve before "
            "assigning CV folds."
        )

    n_participants_minority = manifest.groupby("label")["participant_id"].nunique().min()
    if n_participants_minority < n_splits:
        raise ValueError(
            f"The minority class has only {n_participants_minority} unique "
            f"participants, which is fewer than the requested {n_splits} "
            "folds. Reduce config.modeling.cv_folds or add more data before "
            "assigning CV folds."
        )

    manifest = manifest.reset_index(drop=True).copy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    manifest["cv_fold"] = -1
    n_rows = len(manifest)
    for fold_idx, (_, test_idx) in enumerate(
        sgkf.split(range(n_rows), manifest["label"], groups=manifest["participant_id"])
    ):
        manifest.iloc[test_idx, manifest.columns.get_loc("cv_fold")] = fold_idx

    assert (manifest["cv_fold"] >= 0).all(), "Every row must be assigned to a fold."

    logger.info(
        "Assigned %d-fold StratifiedGroupKFold CV splits (grouped by "
        "participant_id, stratified by label, random_state=%d).",
        n_splits, random_state,
    )
    return manifest


def summarize_folds(manifest_with_folds: pd.DataFrame) -> pd.DataFrame:
    """
    Return a small per-fold summary DataFrame: participant counts, sample
    (recording) counts, and label balance per fold — intended to be printed
    / saved as a sanity check before any model training happens.
    """
    rows = []
    for fold, group in manifest_with_folds.groupby("cv_fold"):
        rows.append({
            "cv_fold": fold,
            "n_participants": group["participant_id"].nunique(),
            "n_recordings": len(group),
            "n_dementia_participants": group.loc[group["label"] == 1, "participant_id"].nunique(),
            "n_control_participants": group.loc[group["label"] == 0, "participant_id"].nunique(),
        })
    return pd.DataFrame(rows).sort_values("cv_fold").reset_index(drop=True)
