"""
XGBoost training (primary model) — Stage 5 implementation.

Public interface:
    train_xgboost(X_train, y_train, config: dict) -> xgboost.XGBClassifier
    save_model(model, path) -> None
    load_model(path) -> xgboost.XGBClassifier
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def train_xgboost(X_train: Any, y_train: Any, config: dict) -> Any:
    """Train an XGBoost classifier on one training fold.

    Args:
        X_train: feature matrix (already imputed/scaled — see
            src.data.preprocessing.build_preprocessing_pipeline(), fit on
            this same training fold only).
        y_train: binary labels (1 = dementia, 0 = no-dementia).
        config: full project config; reads config.modeling.xgboost.

    Returns:
        A fitted xgboost.XGBClassifier.

    Raises:
        ImportError: if xgboost is not installed.
    """
    import xgboost as xgb

    xgb_cfg = config.get("modeling", {}).get("xgboost", {})
    y_train = np.asarray(y_train)
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    # scale_pos_weight compensates for class imbalance (fit on this
    # training fold's own class counts only — never on the full dataset,
    # which would leak information about the held-out fold's composition).
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=xgb_cfg.get("n_estimators", 300),
        max_depth=xgb_cfg.get("max_depth", 4),
        learning_rate=xgb_cfg.get("learning_rate", 0.05),
        random_state=xgb_cfg.get("random_state", 42),
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info(
        "Trained XGBoost on %d samples (%d positive / %d negative, scale_pos_weight=%.3f).",
        len(y_train), n_pos, n_neg, scale_pos_weight,
    )
    return model


def save_model(model: Any, path: Path) -> None:
    """Save a trained XGBoost model via joblib."""
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved XGBoost model to %s.", path)


def load_model(path: Path) -> Any:
    """Load a previously saved XGBoost model via joblib."""
    import joblib

    return joblib.load(Path(path))
