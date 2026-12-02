"""Model training, comparison, selection and persistence.

Workflow
--------
1. Stratified train/test split (the test set is never used for fitting or selection).
2. Each candidate (logistic regression, decision tree, random forest) is wrapped in the
   same preprocessing pipeline and scored with stratified cross-validation on the
   training split only.
3. The final model is chosen on cross-validated ROC-AUC *and* interpretability: the most
   interpretable model whose AUC is within ``AUC_TOLERANCE`` of the best is selected.
4. Held-out test probabilities are stored so every metric in the app is measured.
"""
from __future__ import annotations

import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocessing import build_pipeline

INTERPRETABILITY_RANK = {"Logistic Regression": 0, "Decision Tree": 1, "Random Forest": 2}
BUNDLE_VERSION = 1


def candidate_models() -> dict:
    rs = config.RANDOM_STATE
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, random_state=rs),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=rs),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=15, random_state=rs, n_jobs=1
        ),
    }


def select_model(comparison: list[dict], tolerance: float = config.AUC_TOLERANCE) -> tuple[str, str]:
    """Pick the most interpretable model within ``tolerance`` of the best CV ROC-AUC."""
    best = max(c["cv_auc_mean"] for c in comparison)
    eligible = [c for c in comparison if c["cv_auc_mean"] >= best - tolerance]
    eligible.sort(key=lambda c: (INTERPRETABILITY_RANK.get(c["model"], 9), -c["cv_auc_mean"]))
    chosen = eligible[0]
    best_name = max(comparison, key=lambda c: c["cv_auc_mean"])["model"]
    if chosen["model"] == best_name:
        reason = (
            f"{chosen['model']} had the highest cross-validated ROC-AUC ({chosen['cv_auc_mean']:.3f}) "
            "among the candidates."
        )
    else:
        reason = (
            f"{chosen['model']} (CV ROC-AUC {chosen['cv_auc_mean']:.3f}) is within {tolerance:.2f} of the "
            f"best model, {best_name} ({best:.3f}), and is more interpretable, so it was selected."
        )
    return chosen["model"], reason


def train_and_evaluate(df: pd.DataFrame, dataset_info: dict) -> dict:
    """Train all candidates on ``df`` (schema columns + ``default``) and return a model bundle."""
    X = df[config.RAW_FEATURES].reset_index(drop=True)
    y = df[config.TARGET_COL].astype(int).reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    fitted, comparison, test_probs = {}, [], {}
    for name, estimator in candidate_models().items():
        pipe = build_pipeline(estimator)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        test_probs[name] = probs
        comparison.append(
            {
                "model": name,
                "cv_auc_mean": float(scores.mean()),
                "cv_auc_std": float(scores.std()),
            }
        )

    selected, reason = select_model(comparison)
    pipeline = fitted[selected]

    perm = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=5,
        random_state=config.RANDOM_STATE, n_jobs=1,
    )
    permutation_df = (
        pd.DataFrame(
            {"feature": config.RAW_FEATURES, "importance": perm.importances_mean, "std": perm.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    categories = {
        col: sorted(str(v) for v in df[col].dropna().unique()) for col in config.RAW_CATEGORICAL
    }
    background = X_train.sample(min(config.BACKGROUND_SIZE, len(X_train)), random_state=config.RANDOM_STATE)

    info = dict(dataset_info)
    info.update(
        {
            "n_rows": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "default_rate": float(y.mean()),
            "default_rate_test": float(y_test.mean()),
            "features": list(config.RAW_FEATURES),
        }
    )
    return {
        "bundle_version": BUNDLE_VERSION,
        "pipeline": pipeline,
        "model_name": selected,
        "selection_reason": reason,
        "comparison": comparison,
        "test_probs": test_probs,
        "y_test": y_test.to_numpy(),
        "permutation_importance": permutation_df,
        "categories": categories,
        "background": background.reset_index(drop=True),
        "dataset_info": info,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
