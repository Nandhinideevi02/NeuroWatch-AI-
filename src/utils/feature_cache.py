"""
Feature-table cache provenance/validation — Stage 5 (added after a real
bug: scripts/run_stage5_training.py originally reused any existing
feature-cache CSV purely based on file EXISTENCE, with no check that it
corresponded to the current manifest selection. A cache built from a
`--limit 10` run was silently reused for a DIFFERENT `--limit 10`
selection after the balanced-sampling fix changed which 10 rows that
selection means, producing exactly the single-class XGBoost failure the
balanced-sampling fix was supposed to have already solved.

Design: every cache write also writes a small JSON sidecar file
(`<cache>.meta.json`) recording a deterministic fingerprint of the exact
manifest rows the cache was built from. A cache load recomputes that
fingerprint from the CURRENT working manifest and only reuses the cache
if it matches exactly — falling back to real re-extraction (never
silently proceeding with a possibly-wrong cache) whenever it doesn't.

This module has no dependency on run_stage5_training.py's specific CLI
and is intended to be reused by other Stage 5/6 entry points (ablation,
explanation-stability) that may want to cache an extracted feature table
against a manifest selection.

Public interface:
    compute_manifest_fingerprint(manifest) -> str
    save_feature_cache(feature_table, manifest, cache_path) -> None
    load_feature_cache_if_valid(manifest, cache_path) -> Optional[pandas.DataFrame]
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _meta_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".meta.json")


def compute_manifest_fingerprint(manifest: pd.DataFrame) -> str:
    """Deterministic fingerprint of the EXACT set of rows a feature table
    was (or should be) extracted from.

    Built from sorted (sample_id, participant_id, label) triples — not
    just row count or sample_id alone — so it also changes if the same
    sample_ids were somehow relabeled or reassigned to a different
    participant between runs (a data-integrity change, not just a
    different selection), and is independent of row order.
    """
    required = {"sample_id", "participant_id", "label"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"compute_manifest_fingerprint() requires columns {required}, missing: {missing}")

    triples = sorted(
        f"{row.sample_id}:{row.participant_id}:{row.label}"
        for row in manifest[["sample_id", "participant_id", "label"]].itertuples(index=False)
    )
    canonical = "\n".join(triples)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_feature_cache(feature_table: pd.DataFrame, manifest: pd.DataFrame, cache_path: Path) -> None:
    """Write the feature table CSV plus a provenance sidecar recording
    which exact manifest rows it corresponds to.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(cache_path, index=False)

    fingerprint = compute_manifest_fingerprint(manifest)
    meta = {
        "manifest_fingerprint": fingerprint,
        "n_manifest_rows": int(len(manifest)),
        "sample_ids": sorted(manifest["sample_id"].astype(str).tolist()),
        "saved_at_unix": time.time(),
    }
    _meta_path(cache_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Saved feature cache to %s (%d rows, fingerprint=%s...).",
        cache_path, len(feature_table), fingerprint[:12],
    )


def load_feature_cache_if_valid(manifest: pd.DataFrame, cache_path: Path) -> Optional[pd.DataFrame]:
    """Load `cache_path` ONLY if its provenance sidecar proves it was
    built from exactly the rows in `manifest` (the current working
    manifest — e.g. the output of resolve_working_manifest() for whatever
    --limit is active this run).

    Returns None (never a possibly-wrong cache) if:
        - the cache CSV doesn't exist,
        - its sidecar metadata file doesn't exist (an old cache written
          before this provenance mechanism existed is treated as stale,
          not trusted),
        - the sidecar's fingerprint doesn't match the current manifest's
          fingerprint (built from a different selection/limit, or the
          underlying manifest changed), or
        - as a second, independent check against tampering/corruption:
          the cached CSV's actual sample_id column doesn't exactly match
          the current manifest's sample_id set (defense in depth beyond
          trusting the sidecar alone).

    Every invalidation reason is logged explicitly so a stale-cache
    situation is always visible, never silent.
    """
    cache_path = Path(cache_path)
    meta_path = _meta_path(cache_path)

    if not cache_path.is_file():
        return None

    if not meta_path.is_file():
        logger.warning(
            "Feature cache found at %s but its provenance metadata (%s) is "
            "missing (likely written before cache-provenance checking existed) "
            "— treating as STALE and re-extracting rather than trusting it.",
            cache_path, meta_path,
        )
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Feature cache metadata at %s is unreadable (%s) — treating as STALE.", meta_path, exc)
        return None

    current_fingerprint = compute_manifest_fingerprint(manifest)
    cached_fingerprint = meta.get("manifest_fingerprint")
    if cached_fingerprint != current_fingerprint:
        logger.warning(
            "Feature cache at %s is STALE: it was built from a different manifest "
            "selection (cached fingerprint=%s..., current working manifest "
            "fingerprint=%s...) — e.g. a different --limit value or a different "
            "--limit selection of the same size after a sampling-logic change. "
            "Re-extracting rather than reusing it.",
            cache_path,
            (cached_fingerprint or "MISSING")[:12], current_fingerprint[:12],
        )
        return None

    try:
        cached_table = pd.read_csv(cache_path)
    except Exception as exc:
        logger.warning("Feature cache at %s could not be read (%s) — treating as STALE.", cache_path, exc)
        return None

    if "sample_id" not in cached_table.columns:
        logger.warning("Feature cache at %s has no sample_id column — treating as STALE.", cache_path)
        return None

    cached_sample_ids = set(cached_table["sample_id"].astype(str))
    current_sample_ids = set(manifest["sample_id"].astype(str))
    if cached_sample_ids != current_sample_ids:
        missing_from_cache = current_sample_ids - cached_sample_ids
        extra_in_cache = cached_sample_ids - current_sample_ids
        logger.warning(
            "Feature cache at %s does NOT cover exactly the current working "
            "manifest's sample_ids despite a matching fingerprint (%d missing, "
            "%d unexpected extra) — this should not happen and indicates cache "
            "corruption or manual editing; treating as STALE and re-extracting.",
            cache_path, len(missing_from_cache), len(extra_in_cache),
        )
        return None

    logger.info(
        "Feature cache at %s is VALID for the current working manifest "
        "(%d rows, fingerprint=%s...) — reusing it instead of re-extracting.",
        cache_path, len(cached_table), current_fingerprint[:12],
    )
    return cached_table
