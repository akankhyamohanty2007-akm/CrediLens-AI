"""Evaluation helpers: threshold-based metrics, ROC curve and threshold sweeps.

All functions work from stored held-out test labels and predicted probabilities, so
the numbers shown in the app are always measured, never typed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Metrics for the high-risk (positive) class at a probability threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def roc_points(y_true, y_prob) -> tuple[np.ndarray, np.ndarray, float]:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return fpr, tpr, float(roc_auc_score(y_true, y_prob))


def threshold_sweep(y_true, y_prob, thresholds=None) -> pd.DataFrame:
    """Precision, recall and F1 across thresholds (shows the recall/precision trade-off)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, y_prob, t)
        rows.append({k: m[k] for k in ("threshold", "precision", "recall", "f1", "accuracy")})
    return pd.DataFrame(rows)


def comparison_table(bundle: dict, threshold: float) -> pd.DataFrame:
    """One row per candidate model: cross-validated AUC plus held-out metrics."""
    y_test = bundle["y_test"]
    rows = []
    for item in bundle["comparison"]:
        probs = bundle["test_probs"][item["model"]]
        m = classification_metrics(y_test, probs, threshold)
        rows.append(
            {
                "Model": item["model"],
                "CV ROC-AUC": item["cv_auc_mean"],
                "CV std": item["cv_auc_std"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall (high risk)": m["recall"],
                "F1": m["f1"],
                "Test ROC-AUC": m["roc_auc"],
                "Selected": "Yes" if item["model"] == bundle["model_name"] else "",
            }
        )
    return pd.DataFrame(rows)
