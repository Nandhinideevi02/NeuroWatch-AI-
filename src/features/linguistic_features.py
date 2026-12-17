"""
Linguistic feature extraction (spaCy) — Stage 4 implementation.

Public interface:
    extract_linguistic_features(transcript, nlp) -> dict[str, float]
    load_spacy_model(config) -> spacy.Language
    FEATURE_NAMES: list[str]

Handles empty/very-short transcripts by returning a fixed-schema dict of
NaN/0.0 (documented per-feature below) rather than raising, since an empty
transcript is an expected real outcome (e.g. Whisper produced no speech
for near-silent audio), not a bug to crash on.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Deterministic, ordered feature list — the single source of truth for
# this module's output schema, consumed by feature_fusion.py.
FEATURE_NAMES: list[str] = [
    "word_count",
    "unique_word_count",
    "sentence_count",
    "avg_sentence_length",          # words per sentence
    "avg_word_length",              # characters per word (alphabetic tokens only)
    "type_token_ratio",             # lexical diversity: unique / total words
    "filler_word_count",
    "filler_word_ratio",
    "pronoun_ratio",                # PRON tokens / total tokens
    "function_word_ratio",          # closed-class POS / total tokens
    "noun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "repeated_word_ratio",          # immediate word-repetition rate (disfluency proxy)
    "is_empty_transcript",          # 1.0 if transcript was empty/whitespace-only
]

# Closed-class POS tags treated as "function words" (spaCy's universal POS
# tagset). Content words (NOUN/VERB/ADJ/ADV/PROPN) are excluded.
_FUNCTION_WORD_POS = {"PRON", "DET", "ADP", "AUX", "CCONJ", "SCONJ", "PART"}

# A small, defensible list of common English disfluency/filler tokens.
# Not an exhaustive clinical filler-word inventory — documented as a
# limitation, not presented as a validated disfluency lexicon.
_FILLER_WORDS = {"um", "uh", "erm", "er", "hmm", "like", "you know", "i mean"}


def _empty_feature_dict() -> Dict[str, float]:
    d: Dict[str, float] = {name: 0.0 for name in FEATURE_NAMES}
    d["type_token_ratio"] = float("nan")
    d["avg_sentence_length"] = float("nan")
    d["avg_word_length"] = float("nan")
    d["pronoun_ratio"] = float("nan")
    d["function_word_ratio"] = float("nan")
    d["noun_ratio"] = float("nan")
    d["verb_ratio"] = float("nan")
    d["adjective_ratio"] = float("nan")
    d["adverb_ratio"] = float("nan")
    d["repeated_word_ratio"] = float("nan")
    d["filler_word_ratio"] = float("nan")
    d["is_empty_transcript"] = 1.0
    return d


def load_spacy_model(config: dict) -> "Any":
    """Load the spaCy English pipeline named in
    config.linguistic.spacy_model (default "en_core_web_sm").

    Raises:
        OSError: if the model is not installed (e.g.
            `python -m spacy download en_core_web_sm` was never run, or —
            as observed in this sandbox — the download host is unreachable
            from a restricted-network environment). Callers must catch
            this and report it explicitly rather than silently falling
            back to fabricated linguistic features.
    """
    import spacy

    model_name = config.get("linguistic", {}).get("spacy_model", "en_core_web_sm")
    return spacy.load(model_name)


def extract_linguistic_features(transcript: str, nlp: "Any") -> Dict[str, float]:
    """Extract linguistic features from a transcript.

    Args:
        transcript: raw transcript text (typically Whisper output).
        nlp: a loaded spaCy Language pipeline (see load_spacy_model()).

    Returns:
        Dict with every key in FEATURE_NAMES. For an empty/whitespace-only
        transcript, returns a fixed dict of 0.0 (counts) / NaN (ratios that
        are undefined for zero words) with `is_empty_transcript = 1.0`, so
        downstream code can distinguish "genuinely no speech detected"
        from "measured as zero" rather than silently treating them the
        same.
    """
    if transcript is None or not transcript.strip():
        return _empty_feature_dict()

    doc = nlp(transcript)

    # Words = alphabetic tokens only (excludes punctuation/whitespace).
    word_tokens = [t for t in doc if t.is_alpha]
    word_count = len(word_tokens)

    if word_count == 0:
        return _empty_feature_dict()

    words_lower = [t.text.lower() for t in word_tokens]
    unique_word_count = len(set(words_lower))

    sentences = list(doc.sents)
    sentence_count = max(len(sentences), 1)

    avg_sentence_length = word_count / sentence_count
    avg_word_length = sum(len(t.text) for t in word_tokens) / word_count
    type_token_ratio = unique_word_count / word_count

    filler_count = sum(1 for w in words_lower if w in _FILLER_WORDS)
    filler_ratio = filler_count / word_count

    pos_counts = Counter(t.pos_ for t in word_tokens)
    pronoun_ratio = pos_counts.get("PRON", 0) / word_count
    function_word_count = sum(pos_counts.get(p, 0) for p in _FUNCTION_WORD_POS)
    function_word_ratio = function_word_count / word_count
    noun_ratio = (pos_counts.get("NOUN", 0) + pos_counts.get("PROPN", 0)) / word_count
    verb_ratio = pos_counts.get("VERB", 0) / word_count
    adjective_ratio = pos_counts.get("ADJ", 0) / word_count
    adverb_ratio = pos_counts.get("ADV", 0) / word_count

    repeated = sum(
        1 for i in range(1, len(words_lower)) if words_lower[i] == words_lower[i - 1]
    )
    repeated_word_ratio = repeated / word_count

    return {
        "word_count": float(word_count),
        "unique_word_count": float(unique_word_count),
        "sentence_count": float(sentence_count),
        "avg_sentence_length": float(avg_sentence_length),
        "avg_word_length": float(avg_word_length),
        "type_token_ratio": float(type_token_ratio),
        "filler_word_count": float(filler_count),
        "filler_word_ratio": float(filler_ratio),
        "pronoun_ratio": float(pronoun_ratio),
        "function_word_ratio": float(function_word_ratio),
        "noun_ratio": float(noun_ratio),
        "verb_ratio": float(verb_ratio),
        "adjective_ratio": float(adjective_ratio),
        "adverb_ratio": float(adverb_ratio),
        "repeated_word_ratio": float(repeated_word_ratio),
        "is_empty_transcript": 0.0,
    }
