"""
Model evaluation — Stage 5 implementation.

Public interface:
    evaluate_model(model, X_test, y_test) -> dict
    plot_confusion_matrix(y_test, y_pred, out_path) -> None
    plot_roc_curve(model, X_test, y_test, out_path) -> None
    plot_pr_curve(model, X_test, y_test, out_path) -> None
    aggregate_fold_metrics(fold_metrics: list[dict]) -> dict

Never returns fabricated or placeholder metric values — if a metric
cannot be computed (e.g. ROC-AUC undefined for a single-class test fold),
it is reported as None with an explanatory log message, not a made-up
number.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def evaluate_model(model: Any, X_test: Any, y_test: Any) -> Dict[str, Any]:
    """Compute standard binary-classification metrics for one held-out
    fold/test set.

    Returns:
        Dict with: accuracy, precision, recall (=sensitivity), specificity,
        f1, roc_auc, pr_auc, confusion_matrix (as a nested list
        [[tn, fp], [fn, tp]]), n_samples, n_positive, n_negative.
        roc_auc/pr_auc are None (with a log warning, not a crash or a
        fabricated 0.5/0.0) if y_test contains only one class, since
        AUC is mathematically undefined in that case.
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, confusion_matrix,
    )

    y_test = np.asarray(y_test)
    y_pred = model.predict(X_test)

    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None

    n_classes_present = len(np.unique(y_test))
    roc_auc = None
    pr_auc = None
    if n_classes_present < 2:
        logger.warning(
            "Test fold contains only one class (%d unique label(s)) — "
            "ROC-AUC and PR-AUC are mathematically undefined and are "
            "reported as None, not fabricated.", n_classes_present,
        )
    elif y_proba is not None:
        roc_auc = float(roc_auc_score(y_test, y_proba))
        pr_auc = float(average_precision_score(y_test, y_proba))
    else:
        logger.warning(
            "Model has neither predict_proba nor decision_function — "
            "ROC-AUC/PR-AUC cannot be computed and are reported as None."
        )

    metrics = {
        "n_samples": int(len(y_test)),
        "n_positive": int((y_test == 1).sum()),
        "n_negative": int((y_test == 0).sum()),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_test, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),  # [[tn, fp], [fn, tp]]
    }
    return metrics


def plot_confusion_matrix(y_test: Any, y_pred: Any, out_path: Path) -> None:
    """Save a confusion-matrix heatmap to out_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No-dementia", "Dementia"])
    ax.set_yticklabels(["No-dementia", "Dementia"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved confusion matrix plot to %s.", out_path)


def plot_roc_curve(model: Any, X_test: Any, y_test: Any, out_path: Path) -> None:
    """Save an ROC curve plot. No-ops with a warning (does not write a
    fabricated/empty plot) if y_test has only one class.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score

    y_test = np.asarray(y_test)
    if len(np.unique(y_test)) < 2:
        logger.warning("Cannot plot ROC curve: test fold has only one class present.")
        return
    if not hasattr(model, "predict_proba"):
        logger.warning("Cannot plot ROC curve: model has no predict_proba().")
        return

    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved ROC curve plot to %s.", out_path)


def plot_pr_curve(model: Any, X_test: Any, y_test: Any, out_path: Path) -> None:
    """Save a Precision-Recall curve plot. No-ops with a warning if
    y_test has only one class.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score

    y_test = np.asarray(y_test)
    if len(np.unique(y_test)) < 2:
        logger.warning("Cannot plot PR curve: test fold has only one class present.")
        return
    if not hasattr(model, "predict_proba"):
        logger.warning("Cannot plot PR curve: model has no predict_proba().")
        return

    y_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label=f"PR (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved PR curve plot to %s.", out_path)


def aggregate_fold_metrics(fold_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate a list of per-fold evaluate_model() outputs into
    mean/std across folds. Metrics that were None in ANY fold (e.g.
    roc_auc undefined for a single-class fold) are aggregated only over
    the folds where they were actually computed, with the count of folds
    contributing noted explicitly — never silently treating a None as 0.
    """
    if not fold_metrics:
        raise ValueError("aggregate_fold_metrics() received an empty list.")

    numeric_keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]
    aggregated: Dict[str, Any] = {"n_folds": len(fold_metrics)}

    for key in numeric_keys:
        values = [fm[key] for fm in fold_metrics if fm.get(key) is not None]
        n_contributing = len(values)
        if n_contributing == 0:
            aggregated[f"{key}_mean"] = None
            aggregated[f"{key}_std"] = None
        else:
            aggregated[f"{key}_mean"] = float(np.mean(values))
            aggregated[f"{key}_std"] = float(np.std(values))
        aggregated[f"{key}_n_folds_computed"] = n_contributing
        if n_contributing < len(fold_metrics):
            logger.warning(
                "%s was only computable in %d/%d folds (others had a "
                "single-class test set) — mean/std reflect only the "
                "folds where it was defined.",
                key, n_contributing, len(fold_metrics),
            )

    aggregated["total_samples_evaluated"] = int(sum(fm["n_samples"] for fm in fold_metrics))
    return aggregated
