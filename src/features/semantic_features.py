"""
Semantic feature extraction (Sentence Transformers) — Stage 4 implementation.

ENVIRONMENT NOTE (verified in this sandbox, not assumed): sentence-
transformers depends on PyTorch, and PyTorch's PyPI wheel for this
platform requires several NVIDIA CUDA shared libraries to be present even
for CPU-only use (see docs/dataset.md "Stage 4 audit" for the exact
reproduction). Installing the full CUDA dependency set exceeded this
sandbox's available disk quota during Stage 4 development. This module is
implemented against the real sentence-transformers/torch API and is
expected to run normally in a development environment with adequate disk
space (a few GB) — it has NOT been exercised end-to-end in this sandbox.
`load_sentence_transformer()` raises a clear, typed error if torch/
sentence-transformers cannot be imported, rather than silently returning
fabricated embeddings.

LEAKAGE REQUIREMENT (Section 14 of the master spec — load-bearing, do not
relax): if embeddings are dimensionality-reduced via PCA, the PCA
transform MUST be fit only on the training fold. This module therefore
exposes fit/transform as SEPARATE functions:

    fit_semantic_reducer(train_embeddings, config) -> Optional[PCA]
        Fits (and returns) a PCA object on TRAINING-FOLD embeddings only.
        Returns None if config.semantic.pca_components is null (no
        reduction requested).
    transform_semantic_reducer(embeddings, reducer) -> np.ndarray
        Applies an already-fitted reducer (or is a no-op if reducer is
        None) to ANY fold's embeddings. Never re-fits.

There is deliberately no single "fit_transform_on_everything" convenience
function, to make the leakage mistake harder to make by accident.

Public interface:
    load_sentence_transformer(config) -> SentenceTransformer
    embed_transcript(transcript, model) -> np.ndarray
    extract_semantic_features(transcript, model, config) -> dict[str, float]
    fit_semantic_reducer(train_embeddings, config) -> Optional[PCA]
    transform_semantic_reducer(embeddings, reducer) -> np.ndarray
    FEATURE_NAMES: list[str]
    EMBEDDING_DIMENSIONALITY: dict[str, int]  documented model -> dim map
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Documented output dimensionality of supported sentence-transformer
# models, so dimensionality is known without having to load the model
# (useful for schema/shape checks and for docs/architecture.md). Verified
# against the models' published configs, not measured in this sandbox
# (see module docstring — sentence-transformers could not be executed
# here due to the torch/CUDA disk-space constraint).
EMBEDDING_DIMENSIONALITY: Dict[str, int] = {
    "all-MiniLM-L6-v2": 384,
}

# Derived (non-embedding) semantic features computed from sentence-level
# embeddings within one transcript: coherence between consecutive
# sentences, and overall embedding variance. The raw embedding dimensions
# themselves are NOT part of FEATURE_NAMES here — they are handled
# separately (with the fit-on-train-fold-only PCA machinery below) because
# their dimensionality is configuration-dependent, unlike these fixed
# scalar summaries.
FEATURE_NAMES: list[str] = [
    "semantic_mean_consecutive_similarity",
    "semantic_min_consecutive_similarity",
    "semantic_std_consecutive_similarity",
    "semantic_embedding_variance",
    "semantic_sentence_count",
    "semantic_is_empty_transcript",
]


def load_sentence_transformer(config: dict) -> "Any":
    """Load the sentence-transformers model named in
    config.semantic.model_name.

    Raises:
        ImportError: if sentence-transformers/torch is not installed, or
            (as verified in this sandbox) cannot be installed due to
            environment constraints. Callers must catch this and report
            transcription/embedding as unavailable rather than fabricating
            semantic features.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers (and its torch dependency) is not "
            "available in this environment. See "
            "src/features/semantic_features.py module docstring for the "
            "verified reason this could not be installed in the Stage 4 "
            "development sandbox (torch's PyPI wheel requires CUDA shared "
            "libraries even for CPU use, exceeding available disk quota). "
            "Install torch + sentence-transformers in an environment with "
            "a few GB of free disk to use this function."
        ) from exc

    model_name = config.get("semantic", {}).get("model_name", "all-MiniLM-L6-v2")
    return SentenceTransformer(model_name)


def embed_transcript(transcript: str, model: "Any") -> np.ndarray:
    """Embed every sentence of `transcript` with `model`.

    Returns:
        np.ndarray of shape (n_sentences, embedding_dim). For an empty/
        whitespace-only transcript, returns an array of shape (0, dim)
        rather than raising, so callers can handle it via
        extract_semantic_features()'s explicit empty-transcript branch.
    """
    if transcript is None or not transcript.strip():
        dim = getattr(model, "get_sentence_embedding_dimension", lambda: 0)()
        return np.zeros((0, dim), dtype=np.float32)

    # Simple sentence splitting on terminal punctuation. Feature extraction
    # here does not depend on spaCy so this module has no hard dependency
    # on the linguistic_features model being loaded.
    import re

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript.strip()) if s.strip()]
    if not sentences:
        sentences = [transcript.strip()]

    embeddings = model.encode(sentences, convert_to_numpy=True)
    return np.asarray(embeddings, dtype=np.float32)


def extract_semantic_features(transcript: str, model: "Any", config: dict) -> Dict[str, float]:
    """Extract fixed-schema semantic coherence features from a transcript.

    Args:
        transcript: raw transcript text.
        model: a loaded SentenceTransformer (see load_sentence_transformer()).
        config: full project config (accepted for interface consistency;
            not currently used directly by this function).

    Returns:
        Dict with every key in FEATURE_NAMES.
    """
    if transcript is None or not transcript.strip():
        return {
            "semantic_mean_consecutive_similarity": float("nan"),
            "semantic_min_consecutive_similarity": float("nan"),
            "semantic_std_consecutive_similarity": float("nan"),
            "semantic_embedding_variance": float("nan"),
            "semantic_sentence_count": 0.0,
            "semantic_is_empty_transcript": 1.0,
        }

    embeddings = embed_transcript(transcript, model)
    n_sentences = embeddings.shape[0]

    if n_sentences < 2:
        similarities = np.array([])
    else:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        normalized = embeddings / norms
        similarities = np.array([
            float(np.dot(normalized[i], normalized[i + 1]))
            for i in range(n_sentences - 1)
        ])

    return {
        "semantic_mean_consecutive_similarity": float(np.mean(similarities)) if similarities.size else float("nan"),
        "semantic_min_consecutive_similarity": float(np.min(similarities)) if similarities.size else float("nan"),
        "semantic_std_consecutive_similarity": float(np.std(similarities)) if similarities.size else float("nan"),
        "semantic_embedding_variance": float(np.var(embeddings)) if embeddings.size else float("nan"),
        "semantic_sentence_count": float(n_sentences),
        "semantic_is_empty_transcript": 0.0,
    }


def fit_semantic_reducer(train_embeddings: np.ndarray, config: dict) -> Optional["Any"]:
    """Fit a PCA reducer on TRAINING-FOLD embeddings only.

    Args:
        train_embeddings: shape (n_train_samples, embedding_dim) — must
            come exclusively from the training fold/split. Callers are
            responsible for this; this function does not (and cannot)
            verify fold membership itself.
        config: reads config.semantic.pca_components. If null/None, no
            reduction is performed and this function returns None.

    Returns:
        A fitted sklearn.decomposition.PCA, or None if pca_components is
        not configured.
    """
    n_components = config.get("semantic", {}).get("pca_components")
    if n_components is None:
        return None

    from sklearn.decomposition import PCA

    reducer = PCA(n_components=int(n_components), random_state=config.get("project", {}).get("random_seed", 42))
    reducer.fit(train_embeddings)
    logger.info(
        "Fit semantic PCA reducer on %d training-fold embeddings -> %d components "
        "(explained variance ratio sum=%.4f). This MUST have been fit on the "
        "training fold only.",
        train_embeddings.shape[0], n_components, float(np.sum(reducer.explained_variance_ratio_)),
    )
    return reducer


def transform_semantic_reducer(embeddings: np.ndarray, reducer: Optional["Any"]) -> np.ndarray:
    """Apply an already-fitted reducer to `embeddings`. No-op if reducer is
    None. NEVER calls .fit()/.fit_transform() — only .transform().
    """
    if reducer is None:
        return embeddings
    return reducer.transform(embeddings)
