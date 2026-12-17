"""
LightGBM training (comparison model) — Stage 5 implementation.

Public interface:
    train_lightgbm(X_train, y_train, config: dict) -> lightgbm.LGBMClassifier
    save_model(model, path) -> None
    load_model(path) -> lightgbm.LGBMClassifier
    is_available() -> bool
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def is_available() -> bool:
    """Whether lightgbm can actually be imported in this environment."""
    try:
        import lightgbm  # noqa: F401

        return True
    except ImportError:
        return False


def train_lightgbm(X_train: Any, y_train: Any, config: dict) -> Any:
    """Train a LightGBM classifier on one training fold. Uses the SAME
    feature matrix / preprocessing / participant-level split as
    train_xgboost.train_xgboost() for a fair comparison — this function
    does not itself construct X_train/y_train, it only fits on whatever
    it's given.

    Raises:
        ImportError: if lightgbm is not installed. Callers should check
            is_available() first and skip LightGBM entirely (reporting it
            as blocked) rather than letting this propagate unexpectedly.
    """
    import lightgbm as lgb

    lgbm_cfg = config.get("modeling", {}).get("lightgbm", {})
    y_train = np.asarray(y_train)
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    model = lgb.LGBMClassifier(
        n_estimators=lgbm_cfg.get("n_estimators", 300),
        max_depth=lgbm_cfg.get("max_depth", -1),
        learning_rate=lgbm_cfg.get("learning_rate", 0.05),
        random_state=lgbm_cfg.get("random_state", 42),
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    logger.info(
        "Trained LightGBM on %d samples (%d positive / %d negative, scale_pos_weight=%.3f).",
        len(y_train), n_pos, n_neg, scale_pos_weight,
    )
    return model


def save_model(model: Any, path: Path) -> None:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved LightGBM model to %s.", path)


def load_model(path: Path) -> Any:
    import joblib

    return joblib.load(Path(path))
