"""Momentum / trend features.

A momentum feature is a ratio of a short-window aggregate to a longer-window
aggregate — e.g. ``3M leave / 6M leave``. A value > 0.5 indicates recent
activity is accelerating; below 0.5, decelerating.
"""

from __future__ import annotations

import pandas as pd

_EPS = 1e-12


def add_momentum_ratios(
    df: pd.DataFrame,
    pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Add ``<short>_OVER_<long>`` columns for each (short, long) pair.

    Parameters
    ----------
    df
        Employee-month frame already carrying the numerator/denominator
        columns (e.g. ``SICK_LEAVE_3M``, ``SICK_LEAVE_6M``).
    pairs
        Explicit list of ``(short_column, long_column)`` pairs. When
        ``None``, the default recipe is applied.
    """
    if pairs is None:
        pairs = [
            ("SICK_LEAVE_3M", "SICK_LEAVE_6M"),
            ("ANNUAL_LEAVE_3M", "ANNUAL_LEAVE_6M"),
            ("TRAINING_HRS_3M", "TRAINING_HRS_6M"),
        ]
    df = df.copy()
    for short, long in pairs:
        if short in df.columns and long in df.columns:
            name = f"{short}_OVER_{long}"
            df[name] = df[short] / (df[long].abs() + _EPS)
    return df
