"""Tests for SHAP reason-code suppression and capacity-curve arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hds.modeling.capacity import capacity_curve
from hds.modeling.explain import Explanation, reason_codes

# Protected attribute names that must never surface in output.
_PROTECTED = {"GENDER", "MARITAL_STATUS", "BIRTH_YEAR"}


def _make_scored(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "EMPLOYEE_ID": [f"E{i}" for i in range(n)],
            "AS_OF_DATE": pd.to_datetime(["2024-06-01"] * n),
        }
    )


def _make_explanation(feature_names: list[str], shap_values: np.ndarray) -> Explanation:
    """Build a synthetic Explanation directly — no model required."""
    return Explanation(
        shap_values=shap_values,
        feature_names=feature_names,
        base_value=0.0,
    )


# ---------------------------------------------------------------------------
# Reason-code suppression
# ---------------------------------------------------------------------------
def test_reason_codes_suppresses_protected_attributes():
    """Protected attributes must not appear in TOP_RISK_DRIVERS or TOP_RISK_FEATURES
    even when they have the highest positive SHAP values."""
    # Feature list: put protected attributes first with largest SHAP values.
    feature_names = [
        "num__GENDER",
        "num__MARITAL_STATUS",
        "num__BIRTH_YEAR",
        "num__EMP_LENGTH_YRS",
        "num__BASE_SALARY_VS_PEER",
    ]
    # All rows have protected attributes ranked highest by SHAP value.
    shap_values = np.array(
        [
            [0.9, 0.8, 0.7, 0.3, 0.2],
            [0.9, 0.8, 0.7, 0.3, 0.2],
        ]
    )
    explanation = _make_explanation(feature_names, shap_values)
    scored = _make_scored(n=2)
    out = reason_codes(explanation, scored, top_k=3)

    for col in ("TOP_RISK_DRIVERS", "TOP_RISK_FEATURES"):
        for val in out[col]:
            for protected in _PROTECTED:
                assert protected not in val, (
                    f"Protected attribute {protected!r} appeared in {col}: {val!r}"
                )


# ---------------------------------------------------------------------------
# Capacity-curve arithmetic
# ---------------------------------------------------------------------------
def test_capacity_curve_net_value_equals_avoided_minus_cost():
    """net_value must equal estimated_attrition_cost_avoided - estimated_review_cost
    for every row of the capacity curve."""
    rng = np.random.default_rng(0)
    n = 500
    y_true = rng.binomial(1, 0.1, size=n)
    scores = rng.random(size=n)

    curve = capacity_curve(y_true, scores)

    diff = (
        curve["estimated_attrition_cost_avoided"]
        - curve["estimated_review_cost"]
        - curve["net_value"]
    )
    assert (diff.abs() < 1e-6).all(), (
        "net_value does not equal avoided_cost - review_cost for all rows"
    )


def test_capacity_curve_monotone_scores_tp_count():
    """With a perfect score ordering, true_positives at capacity k equals
    min(k, total_positives)."""
    # 20 positives ranked at the top, 80 negatives at the bottom.
    total = 100
    total_positives = 20
    y_true = np.array([1] * total_positives + [0] * (total - total_positives))
    # Scores descend: positives get scores 1.0 down to 0.81, negatives lower.
    scores = np.concatenate(
        [
            np.linspace(1.0, 0.81, total_positives),
            np.linspace(0.80, 0.01, total - total_positives),
        ]
    )

    # Use capacities that span below and above the positive count.
    capacities_pct = (0.05, 0.10, 0.15, 0.20, 0.25)
    curve = capacity_curve(y_true, scores, capacities_pct=capacities_pct)

    for _, row in curve.iterrows():
        k = int(row["review_capacity"])
        expected_tp = min(k, total_positives)
        assert int(row["true_positives"]) == expected_tp, (
            f"At capacity {k}, expected true_positives={expected_tp}, "
            f"got {row['true_positives']}"
        )
