"""
Logistic Regression (interpretable baseline) — Stage 5 implementation.

Included per Stage 5 requirements as a simple, interpretable comparison
point against the gradient-boosted tree models (train_xgboost.py,
train_lightgbm.py) — never as the primary model.

Public interface:
    train_logistic_regression(X_train, y_train, config: dict) -> sklearn.linear_model.LogisticRegression
    save_model(model, path) -> None
    load_model(path) -> sklearn.linear_model.LogisticRegression
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def train_logistic_regression(X_train: Any, y_train: Any, config: dict) -> Any:
    """Train a Logistic Regression classifier on one training fold.

    Args:
        X_train: feature matrix, already imputed/scaled (required —
            logistic regression is scale-sensitive, unlike tree models).
        y_train: binary labels.
        config: full project config; reads config.modeling.logistic_regression.
    """
    from sklearn.linear_model import LogisticRegression

    lr_cfg = config.get("modeling", {}).get("logistic_regression", {})
    model = LogisticRegression(
        max_iter=lr_cfg.get("max_iter", 2000),
        C=lr_cfg.get("C", 1.0),
        random_state=lr_cfg.get("random_state", 42),
        class_weight=lr_cfg.get("class_weight", "balanced"),
    )
    model.fit(X_train, y_train)
    logger.info("Trained Logistic Regression on %d samples.", len(y_train))
    return model


def save_model(model: Any, path: Path) -> None:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved Logistic Regression model to %s.", path)


def load_model(path: Path) -> Any:
    import joblib

    return joblib.load(Path(path))
