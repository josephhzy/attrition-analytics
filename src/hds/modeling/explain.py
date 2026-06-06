"""SHAP-based explanations with HR-readable reason codes.

For every flagged employee we want two kinds of output:

1. A ranked list of the features that pushed the prediction *towards* a
   resignation risk ("why is this person flagged?").
2. A ranked list of the features that pushed the prediction *away* from
   risk ("what's protective about this person?").

The reason codes are plain-English strings built from the SHAP values —
e.g. "leave ratio rising (3M/6M = 0.72)". They are safe to share with line
managers and explicitly avoid revealing protected attributes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from hds.modeling.pipeline import FittedModel

# Columns that should never appear in a reason code, even if they end up
# in the model's feature list — they tend to carry protected-attribute
# information (gender, marital status) that shouldn't be shown to managers.
_SUPPRESSED_IN_REASONS: frozenset[str] = frozenset(
    {"GENDER", "MARITAL_STATUS", "BIRTH_YEAR", "GENERATION"}
)


# ---------------------------------------------------------------------------
# Friendly labels — keeps output presentable without needing a data dictionary.
# ---------------------------------------------------------------------------
_FRIENDLY_LABELS: dict[str, str] = {
    "SICK_LEAVE_3M_OVER_SICK_LEAVE_6M": "recent sick-leave share (3M / 6M)",
    "TRAINING_HRS_3M_OVER_TRAINING_HRS_6M": "recent training share (3M / 6M)",
    "ANNUAL_LEAVE_3M_OVER_ANNUAL_LEAVE_6M": "recent annual-leave share (3M / 6M)",
    "BASE_SALARY_VS_PEER": "salary vs peer-group mean",
    "TRAINING_HRS_6M_VS_PEER": "training hours vs peers",
    "SICK_LEAVE_6M_VS_PEER": "sick-leave vs peers",
    "NET_RESIGNED_NEIGHBOURS": "neighbours who recently resigned",
    "NET_RESIGNED_NEIGHBOUR_RATIO": "share of neighbours who recently resigned",
    "NET_IN_DEGREE_CENTRALITY": "recognition-network influence",
    "JOB_SEEKING_FLAG": "recent internal job applications",
    "INTERNAL_JOB_APPS_6M": "internal job applications in the last 6 months",
    "EMP_LENGTH_YRS": "tenure (years)",
    "PERF_BAND": "performance band",
    "LEAVE_MIX_SICK_SHARE_3M": "sick-leave share of total leave (3M)",
    "TRAINING_HRS_PER_TENURE_YR": "training hours per year of tenure",
}


def friendly(name: str) -> str:
    return _FRIENDLY_LABELS.get(name, name.replace("_", " ").lower())


# ---------------------------------------------------------------------------
# SHAP explainer
# ---------------------------------------------------------------------------
@dataclass
class Explanation:
    """Container holding SHAP values aligned to a scored frame."""

    shap_values: np.ndarray  # (n_rows, n_features_after_preprocess)
    feature_names: list[str]
    base_value: float

    def to_frame(self, ids: pd.Series) -> pd.DataFrame:
        df = pd.DataFrame(self.shap_values, columns=self.feature_names)
        df.insert(0, "EMPLOYEE_ID", ids.values)
        return df


def explain(
    model: FittedModel,
    df: pd.DataFrame,
    background_size: int = 200,
    random_state: int = 42,
) -> Explanation:
    """Compute SHAP values for every row in ``df``.

    The explainer strategy is estimator-aware:

    * Linear models (``LogisticRegression`` etc.) use
      :class:`shap.LinearExplainer` — exact and fast.
    * Tree models (``RandomForestClassifier``, ``LGBMClassifier``, ...)
      use :class:`shap.TreeExplainer` — exact and fast for trees.
    * Anything else falls back to :class:`shap.Explainer` with a
      predict-proba wrapper (permutation-style, slower but
      model-agnostic).

    This keeps the public interface stable as the estimator family
    changes.
    """
    X = df[model.training_features]
    preprocess = model.pipeline.named_steps["preprocess"]
    selector = model.pipeline.named_steps["select"]
    estimator = model.pipeline.named_steps["model"]

    X_transformed = preprocess.transform(X)
    X_selected = selector.transform(X_transformed)

    all_feature_names = list(preprocess.get_feature_names_out())
    support = selector.get_support()
    feature_names = [n for n, keep in zip(all_feature_names, support) if keep]

    # Sample a background set — keeps runtime predictable on larger frames.
    if X_selected.shape[0] > background_size:
        idx = np.random.default_rng(random_state).choice(
            X_selected.shape[0], size=background_size, replace=False
        )
        background = X_selected[idx]
    else:
        background = X_selected

    values, base_value = _compute_shap_values(estimator, background, X_selected)
    return Explanation(
        shap_values=np.asarray(values),
        feature_names=feature_names,
        base_value=float(base_value),
    )


# Class names of estimators that should use SHAP's ``TreeExplainer``. We
# match on class name rather than ``isinstance`` so lightgbm stays an
# optional import.
_TREE_MODEL_NAMES: frozenset[str] = frozenset(
    {
        "RandomForestClassifier",
        "ExtraTreesClassifier",
        "GradientBoostingClassifier",
        "LGBMClassifier",
        "XGBClassifier",
        "CatBoostClassifier",
    }
)

_LINEAR_MODEL_NAMES: frozenset[str] = frozenset(
    {"LogisticRegression", "RidgeClassifier", "SGDClassifier"}
)


def _compute_shap_values(
    estimator: object, background: np.ndarray, X: np.ndarray
) -> tuple[np.ndarray, float]:
    """Dispatch to the correct SHAP explainer for ``estimator``."""
    name = type(estimator).__name__

    if name in _LINEAR_MODEL_NAMES:
        explainer = shap.LinearExplainer(estimator, background)
        values = np.asarray(explainer.shap_values(X))
        base = _scalar_base_value(explainer.expected_value)
        return values, base

    if name in _TREE_MODEL_NAMES:
        explainer = shap.TreeExplainer(estimator)
        raw = explainer.shap_values(X)
        values = _select_positive_class(raw)
        base = _scalar_base_value(explainer.expected_value, positive_class=True)
        return values, base

    # Model-agnostic fallback. Uses predict_proba on the positive class.
    def _predict(x: np.ndarray) -> np.ndarray:
        return estimator.predict_proba(x)[:, 1]  # type: ignore[attr-defined]

    explainer = shap.Explainer(_predict, background)
    result = explainer(X)
    values = np.asarray(result.values)
    base = _scalar_base_value(result.base_values)
    return values, base


def _select_positive_class(raw: object) -> np.ndarray:
    """Tree explainers return per-class arrays for multi-class output."""
    if isinstance(raw, list) and len(raw) == 2:
        return np.asarray(raw[1])
    arr = np.asarray(raw)
    # Some versions return shape (n, n_features, n_classes).
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return arr[..., 1]
    return arr


def _scalar_base_value(value: object, positive_class: bool = False) -> float:
    """Coerce the possibly-array ``expected_value`` into a float."""
    if np.isscalar(value):
        return float(value)  # type: ignore[arg-type]
    arr = np.asarray(value)
    if arr.ndim == 0:
        return float(arr)
    if positive_class and arr.size == 2:
        return float(arr[1])
    return float(arr.ravel()[0])


# ---------------------------------------------------------------------------
# Reason codes
# ---------------------------------------------------------------------------
def reason_codes(
    explanation: Explanation,
    scored: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    """Produce top-k risk drivers and protective factors per row.

    Output columns:

    * ``TOP_RISK_DRIVERS`` — semicolon-separated plain-English phrases.
    * ``TOP_PROTECTIVE_FACTORS`` — same, for negative SHAP contributions.
    * ``TOP_RISK_FEATURES`` — **structured** pipe-separated list of raw
      feature names (after ``ColumnTransformer`` prefix stripping). This
      is the stable contract that downstream consumers — e.g. the
      intervention recommender — should match on, rather than the
      free-text phrases which are deliberately subject to wording drift.

    Protected attributes are filtered from both the structured list and
    the free-text phrases.
    """
    shap_values = explanation.shap_values
    feats = explanation.feature_names

    risk_phrases: list[str] = []
    risk_features: list[str] = []
    protective_phrases: list[str] = []
    protective_features: list[str] = []

    for row in shap_values:
        ordered = np.argsort(row)[::-1]  # descending
        pos_ids = [i for i in ordered if row[i] > 0 and _allowed(feats[i])][:top_k]
        neg_ids = [i for i in ordered[::-1] if row[i] < 0 and _allowed(feats[i])][:top_k]

        risk_phrases.append("; ".join(_phrase(feats[i], row[i]) for i in pos_ids))
        protective_phrases.append("; ".join(_phrase(feats[i], row[i]) for i in neg_ids))
        risk_features.append("|".join(_strip_prefix(feats[i]) for i in pos_ids))
        protective_features.append("|".join(_strip_prefix(feats[i]) for i in neg_ids))

    out = scored[["EMPLOYEE_ID", "AS_OF_DATE"]].reset_index(drop=True).copy()
    out["TOP_RISK_DRIVERS"] = risk_phrases
    out["TOP_PROTECTIVE_FACTORS"] = protective_phrases
    out["TOP_RISK_FEATURES"] = risk_features
    out["TOP_PROTECTIVE_FEATURES"] = protective_features
    return out


def _strip_prefix(feature_name: str) -> str:
    """Remove the ``num__`` / ``cat__`` ``ColumnTransformer`` prefix."""
    return feature_name.split("__", 1)[-1]


def _allowed(feature_name: str) -> bool:
    """Drop reason codes that mention protected attributes."""
    stem = _strip_prefix(feature_name)
    return not any(stem == s or stem.startswith(s + "_") for s in _SUPPRESSED_IN_REASONS)


def _phrase(name: str, shap_value: float) -> str:
    clean = _strip_prefix(name)
    direction = "raises" if shap_value > 0 else "lowers"
    return f"{friendly(clean)} {direction} risk (Δ={shap_value:+.2f})"
