"""Peer comparison features.

For each numeric metric we divide an employee's value by the mean of their
peer group in the same snapshot. A ``compa_ratio``-style signal of
``0.7`` means the employee earns 30 % less than peers in their grade and
department — a classic attrition driver.
"""

from __future__ import annotations

import pandas as pd

_EPS = 1e-12


def add_peer_ratios(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    peer_keys: list[str] | None = None,
    suffix: str = "_VS_PEER",
) -> pd.DataFrame:
    """Add ``<metric><suffix>`` = value / peer-group mean.

    Parameters
    ----------
    df
        Employee-month frame.
    metrics
        Numeric columns to compute peer ratios for.
    peer_keys
        Columns defining the peer group. Employees sharing all of these
        values on the same ``AS_OF_DATE`` are considered peers.
    suffix
        Appended to the original column name to form the new column name.
    """
    if metrics is None:
        metrics = ["BASE_SALARY", "TRAINING_HRS_6M", "SICK_LEAVE_6M"]
    if peer_keys is None:
        peer_keys = ["AS_OF_DATE", "DEPARTMENT", "GRADE_BAND"]

    df = df.copy()
    group_cols = [c for c in peer_keys if c in df.columns]
    if not group_cols:
        return df

    for metric in metrics:
        if metric not in df.columns:
            continue
        peer_mean = df.groupby(group_cols, observed=True)[metric].transform("mean")
        df[f"{metric}{suffix}"] = df[metric] / (peer_mean.abs() + _EPS)
    return df
