"""Miscellaneous ratio and derived features."""

from __future__ import annotations

import pandas as pd

_EPS = 1e-12


def add_compa_style_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple ratio features expressed in HR-friendly units."""
    df = df.copy()
    if {"SICK_LEAVE_3M", "ANNUAL_LEAVE_3M"} <= set(df.columns):
        df["LEAVE_MIX_SICK_SHARE_3M"] = df["SICK_LEAVE_3M"] / (
            df["SICK_LEAVE_3M"] + df["ANNUAL_LEAVE_3M"] + _EPS
        )
    if {"TRAINING_HRS_6M", "EMP_LENGTH_YRS"} <= set(df.columns):
        df["TRAINING_HRS_PER_TENURE_YR"] = df["TRAINING_HRS_6M"] / (
            df["EMP_LENGTH_YRS"].clip(lower=0.5)
        )
    if "INTERNAL_JOB_APPS_6M" in df.columns:
        df["JOB_SEEKING_FLAG"] = (df["INTERNAL_JOB_APPS_6M"] > 0).astype(int)
    return df
