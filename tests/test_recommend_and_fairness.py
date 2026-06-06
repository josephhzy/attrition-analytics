"""Tests for the feature-ID recommender and the hardened fairness report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hds.modeling.fairness import subgroup_metrics
from hds.serving.recommend import recommend


# ---------------------------------------------------------------------------
# Recommender — now driven by structured TOP_RISK_FEATURES, not free text.
# ---------------------------------------------------------------------------
def test_recommend_matches_on_feature_names_not_phrases():
    df = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A", "B", "C", "D"],
            "AS_OF_DATE": pd.to_datetime(["2024-06-01"] * 4),
            # phrases deliberately made uninformative to prove we match
            # on the structured column and not on free text
            "TOP_RISK_DRIVERS": ["(text rendered for humans)"] * 4,
            "TOP_RISK_FEATURES": [
                "BASE_SALARY_VS_PEER|TENURE_BAND",
                "NET_RESIGNED_NEIGHBOURS",
                "INTERNAL_JOB_APPS_6M|PERF_BAND",
                "",  # no risk features — falls back to default
            ],
        }
    )
    out = recommend(df)
    suggestions = dict(zip(out["EMPLOYEE_ID"], out["SUGGESTED_INTERVENTION"]))
    assert "compensation review" in suggestions["A"]
    assert "team-health" in suggestions["B"]
    # INTERNAL_JOB_APPS_6M is ranked above PERF_BAND in the rule list
    assert "career conversation" in suggestions["C"]
    assert "stay-interview" in suggestions["D"]


def test_recommend_survives_missing_risk_features_column():
    df = pd.DataFrame({"EMPLOYEE_ID": ["A"], "AS_OF_DATE": pd.to_datetime(["2024-06-01"])})
    out = recommend(df)
    assert out["SUGGESTED_INTERVENTION"].iloc[0].startswith("stay-interview")


# ---------------------------------------------------------------------------
# Fairness — unstable subgroups must be tagged, not silently dropped.
# ---------------------------------------------------------------------------
def test_fairness_tags_small_subgroups_as_unstable():
    rng = np.random.default_rng(0)
    big = pd.DataFrame(
        {
            "GRADE_BAND": ["Analyst"] * 200,
            "LABEL": rng.binomial(1, 0.1, size=200),
            "SCORE": rng.random(200),
            "FLAG": rng.binomial(1, 0.1, size=200),
        }
    )
    tiny = pd.DataFrame(
        {
            "GRADE_BAND": ["Leadership"] * 5,
            "LABEL": [0, 0, 0, 0, 1],
            "SCORE": [0.1, 0.2, 0.3, 0.4, 0.9],
            "FLAG": [0, 0, 0, 0, 1],
        }
    )
    df = pd.concat([big, tiny], ignore_index=True)
    out = subgroup_metrics(df, "LABEL", "SCORE", "GRADE_BAND", min_n=30)
    status = dict(zip(out["value"], out["status"]))
    assert status["Leadership"] == "unstable"
    assert status["Analyst"] in {"ok", "flag_rate_high", "flag_rate_low"}


def test_fairness_flags_skewed_flag_rates():
    # Build a subgroup whose scores are shifted upward so it is flagged
    # at a disproportionate rate.
    rng = np.random.default_rng(1)
    a = pd.DataFrame(
        {
            "GROUP": ["A"] * 400,
            "LABEL": rng.binomial(1, 0.1, size=400),
            "SCORE": rng.random(400),
            "FLAG": 0,
        }
    )
    b = pd.DataFrame(
        {
            "GROUP": ["B"] * 400,
            "LABEL": rng.binomial(1, 0.1, size=400),
            "SCORE": rng.random(400) * 0.3 + 0.7,  # shifted up
            "FLAG": 0,
        }
    )
    df = pd.concat([a, b], ignore_index=True)
    out = subgroup_metrics(df, "LABEL", "SCORE", "GROUP", percentile=0.9)
    status = dict(zip(out["value"], out["status"]))
    # B should be flagged at an elevated rate; A depressed.
    assert status["B"] == "flag_rate_high"
    assert status["A"] == "flag_rate_low"
