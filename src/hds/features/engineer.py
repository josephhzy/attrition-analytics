"""Orchestrator that composes the individual feature patterns.

Usage::

    from hds.features.engineer import engineer_features
    df_features = engineer_features(employees, recognition=recognition, intranet=intranet)

The result is the input ``employees`` frame with extra columns appended.
Every pattern defends against missing inputs so this function is safe to
call on partial data (for example when re-scoring a single month).
"""

from __future__ import annotations

import pandas as pd

from hds.features.momentum import add_momentum_ratios
from hds.features.network import add_network_features
from hds.features.peer_compare import add_peer_ratios
from hds.features.ratios import add_compa_style_ratios
from hds.features.rolling import add_rolling_sums


def engineer_features(
    employees: pd.DataFrame,
    recognition: pd.DataFrame | None = None,
    intranet: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply every feature pattern in turn and return the combined frame."""
    n0 = len(employees)
    df = employees.copy()

    df = add_momentum_ratios(df)
    df = add_peer_ratios(df)
    df = add_compa_style_ratios(df)

    if intranet is not None:
        merged = df.merge(intranet, on=["EMPLOYEE_ID", "AS_OF_DATE"], how="left")
        merged = add_rolling_sums(merged)
        df = merged

    if recognition is not None:
        df = add_network_features(df, recognition)

    if len(df) != n0:
        raise RuntimeError(f"feature engineering changed row count: {n0} -> {len(df)}")
    return df


def default_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the candidate feature list — numeric columns minus ids/label.

    Only numeric columns are returned. String/category columns such as
    ``GRADE_BAND``, ``DEPARTMENT``, and ``GENERATION`` are not included
    here; callers that want to include categorical features should extend
    this list explicitly before passing it to :func:`hds.modeling.pipeline.fit`.
    """
    exclude = {
        "EMPLOYEE_ID",
        "SUP_ID",
        "AS_OF_DATE",
        "ASOF_MONTH",
        "HIRE_DATE",
        "TENDER_DATE",
        "TENDER_DATE_FINAL",
        "LABEL",
        "COUNTRY",
    }
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
