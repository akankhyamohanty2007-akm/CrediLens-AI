"""Model explainability.

Every explanation is computed from the fitted model and the applicant's actual inputs.

* Logistic regression  -> SHAP ``LinearExplainer`` (exact contributions in log-odds).
  If SHAP is unavailable: coefficient x deviation from the reference average, which is
  mathematically identical for a linear model.
* Decision tree / random forest -> SHAP ``TreeExplainer`` (probability units).
* Any other case, or if SHAP fails -> single-feature occlusion: the change in predicted
  probability when one input is replaced by values from reference applicants.

Contributions from one-hot columns are summed back to the feature they came from, so the
explanation speaks in terms of applicant attributes rather than encoded columns.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocessing import add_engineered_features, feature_group, transformed_feature_names


@dataclass
class ExplainerContext:
    pipeline: object
    background_raw: pd.DataFrame
    background_t: np.ndarray
    feature_names: list[str]
    groups: list[str]
    baseline_probability: float
    method: str
    unit: str
    base_value: float | None = None
    _explainer: object = field(default=None, repr=False)


def build_explainer(bundle: dict) -> ExplainerContext:
    """Prepare an explainer for the bundle's selected model."""
    pipe = bundle["pipeline"]
    clf = pipe.named_steps["clf"]
    background_raw = bundle["background"]
    background_t = np.asarray(pipe[:-1].transform(background_raw), dtype=float)
    names = transformed_feature_names(pipe)
    groups = [feature_group(n) for n in names]
    baseline = float(pipe.predict_proba(background_raw)[:, 1].mean())

    ctx = ExplainerContext(
        pipeline=pipe,
        background_raw=background_raw,
        background_t=background_t,
        feature_names=names,
        groups=groups,
        baseline_probability=baseline,
        method="Occlusion (model-agnostic)",
        unit="probability",
    )

    if isinstance(clf, LogisticRegression):
        ctx.unit = "log-odds"
        ctx.base_value = float(clf.intercept_[0] + background_t.mean(axis=0) @ clf.coef_[0])
        try:
            import shap

            masker = shap.maskers.Independent(background_t, max_samples=len(background_t))
            ctx._explainer = shap.LinearExplainer(clf, masker)
            ctx.method = "SHAP (linear explainer)"
        except Exception:  # noqa: BLE001 - SHAP missing or incompatible: use the exact equivalent
            ctx._explainer = None
            ctx.method = "Coefficient x deviation from average (linear model)"
    elif isinstance(clf, (DecisionTreeClassifier, RandomForestClassifier)):
        try:
            import shap

            ctx._explainer = shap.TreeExplainer(clf)
            ev = np.atleast_1d(ctx._explainer.expected_value)
            ctx.base_value = float(ev[-1])
            ctx.method = "SHAP (tree explainer)"
            ctx.unit = "probability"
        except Exception:  # noqa: BLE001
            ctx._explainer = None
    return ctx


# --------------------------------------------------------------------------- #
# Raw SHAP / contribution values in encoded space
# --------------------------------------------------------------------------- #
def _encoded_values(ctx: ExplainerContext, Xt: np.ndarray) -> np.ndarray | None:
    """Per-encoded-column contributions, shape (n, p); None when occlusion must be used."""
    clf = ctx.pipeline.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        if ctx._explainer is not None:
            try:
                return np.asarray(ctx._explainer.shap_values(Xt), dtype=float).reshape(len(Xt), -1)
            except Exception:  # noqa: BLE001
                pass
        return clf.coef_[0] * (Xt - ctx.background_t.mean(axis=0))
    if ctx._explainer is not None:
        try:
            vals = ctx._explainer.shap_values(Xt, check_additivity=False)
            if isinstance(vals, list):
                vals = vals[-1]
            vals = np.asarray(vals, dtype=float)
            if vals.ndim == 3:
                vals = vals[:, :, -1]
            return vals
        except Exception:  # noqa: BLE001
            return None
    return None


def _occlusion(ctx: ExplainerContext, row_raw: pd.DataFrame, n_ref: int = 60) -> pd.Series:
    """Change in P(default) when each raw input is replaced by reference-applicant values."""
    base = float(ctx.pipeline.predict_proba(row_raw)[:, 1][0])
    ref = ctx.background_raw.sample(min(n_ref, len(ctx.background_raw)), random_state=0).reset_index(drop=True)
    out = {}
    for col in config.RAW_FEATURES:
        replaced = pd.concat([row_raw] * len(ref), ignore_index=True)
        replaced[col] = ref[col].to_numpy()
        out[col] = base - float(ctx.pipeline.predict_proba(replaced)[:, 1].mean())
    return pd.Series(out)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _money(v: float) -> str:
    return f"{config.CURRENCY}{v:,.0f}"


def format_value(feature: str, engineered_row: pd.Series) -> str:
    """Readable value of a feature for the explanation table."""
    src = config.DISPLAY_SOURCE.get(feature, feature)
    v = engineered_row.get(src)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "not provided"
    if src in ("annual_income", "loan_amount"):
        return _money(float(v))
    if src == "monthly_obligations":
        return f"{_money(float(v))} / month"
    if src == "loan_to_income":
        return f"{float(v):.0%} of annual income"
    if src in ("loan_payment_to_income", "obligations_to_income"):
        return f"{float(v):.0%} of monthly income"
    if src == "employment_years":
        return f"{float(v):g} years"
    if src == "loan_term_months":
        return f"{int(v)} months"
    if src in ("age", "num_existing_loans"):
        return f"{int(v)}"
    return str(v)


def _group_contributions(ctx: ExplainerContext, values: np.ndarray) -> pd.Series:
    return pd.Series(values).groupby(ctx.groups).sum()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def explain_applicant(ctx: ExplainerContext, inputs: dict) -> dict:
    """Explain one prediction.

    Returns a dict with the predicted probability, the reference (average) risk, a table of
    per-feature contributions sorted by size, the method used and a plain-language summary.
    """
    row_raw = pd.DataFrame([{c: inputs.get(c) for c in config.RAW_FEATURES}])
    prob = float(ctx.pipeline.predict_proba(row_raw)[:, 1][0])
    engineered = add_engineered_features(row_raw).iloc[0]

    Xt = np.asarray(ctx.pipeline[:-1].transform(row_raw), dtype=float)
    enc = _encoded_values(ctx, Xt)
    method, unit = ctx.method, ctx.unit
    if enc is not None:
        contrib = _group_contributions(ctx, enc[0])
    else:
        contrib = _occlusion(ctx, row_raw)
        method, unit = "Occlusion (model-agnostic)", "probability"

    df = pd.DataFrame({"feature": contrib.index, "contribution": contrib.to_numpy()})
    df["label"] = df["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    df["value"] = df["feature"].map(lambda f: format_value(f, engineered))
    total = df["contribution"].abs().sum()
    df["share"] = df["contribution"].abs() / total if total > 0 else 0.0
    df["effect"] = np.where(df["contribution"] > 0, "Raises risk", np.where(df["contribution"] < 0, "Lowers risk", "Neutral"))
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    return {
        "probability": prob,
        "baseline_probability": ctx.baseline_probability,
        "contributions": df,
        "method": method,
        "unit": unit,
        "summary": build_summary(prob, ctx.baseline_probability, df),
    }


def build_summary(probability: float, baseline: float, contrib: pd.DataFrame) -> str:
    """Plain-language explanation generated from the actual contributions."""
    significant = contrib[contrib["share"] >= 0.04]
    up = significant[significant["contribution"] > 0].head(3)
    down = significant[significant["contribution"] < 0].head(2)

    diff = probability - baseline
    if abs(diff) < 0.03:
        direction = "close to"
    elif diff > 0:
        direction = "higher than"
    else:
        direction = "lower than"
    text = (
        f"The model estimates a {probability:.0%} probability of default, {direction} the "
        f"{baseline:.0%} average for the reference applicants."
    )

    def describe(rows: pd.DataFrame) -> str:
        parts = [f"{r.label.lower()} ({r.value})" for r in rows.itertuples()]
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    if len(up):
        text += f" Risk is pushed up mainly by {describe(up)}."
    if len(down):
        text += f" It is held down by {describe(down)}."
    if not len(up) and not len(down):
        text += " No single factor stands out; the inputs are close to the reference average."
    return text


def global_importance(ctx: ExplainerContext, bundle: dict) -> tuple[pd.DataFrame, str]:
    """Mean absolute contribution per feature over the reference applicants.

    Falls back to the model's own importances if SHAP values are unavailable.
    """
    enc = _encoded_values(ctx, ctx.background_t)
    if enc is not None:
        imp = pd.Series(np.abs(enc).mean(axis=0)).groupby(ctx.groups).sum()
        method = ctx.method
    else:
        clf = ctx.pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp = pd.Series(clf.feature_importances_).groupby(ctx.groups).sum()
            method = "Model feature importances"
        else:
            imp = bundle["permutation_importance"].set_index("feature")["importance"].clip(lower=0)
            method = "Permutation importance"
    df = pd.DataFrame({"feature": imp.index, "importance": imp.to_numpy()})
    df["label"] = df["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    return df.sort_values("importance", ascending=False).reset_index(drop=True), method


def shap_matrix(ctx: ExplainerContext) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Encoded SHAP values for the reference sample (for the beeswarm plot), or None."""
    if not ctx.method.startswith("SHAP"):
        return None
    enc = _encoded_values(ctx, ctx.background_t)
    if enc is None:
        return None
    return enc, ctx.background_t, ctx.feature_names
