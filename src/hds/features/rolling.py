"""Rolling-window aggregation features.

Given a monthly time series per employee (intranet searches, page views,
etc.) this module computes trailing sums across 3, 6 and 12 months.
``min_periods=1`` ensures early snapshots still produce a value.
"""

from __future__ import annotations

import pandas as pd


def add_rolling_sums(
    df: pd.DataFrame,
    id_col: str = "EMPLOYEE_ID",
    date_col: str = "AS_OF_DATE",
    columns: list[str] | None = None,
    windows: tuple[int, ...] = (3, 6, 12),
) -> pd.DataFrame:
    """Add trailing rolling sums per employee for each window in months.

    The input frame is expected to have one row per ``(id_col, date_col)``
    pair and monthly cadence. Rows are sorted within the function; the
    caller's ordering is restored before return.
    """
    if columns is None:
        columns = ["INTRANET_SEARCHES", "INTRANET_PAGE_VIEWS"]

    df = df.copy()
    original_order = df.index
    df = df.sort_values([id_col, date_col]).reset_index(drop=True)

    for col in columns:
        if col not in df.columns:
            continue
        grouped = df.groupby(id_col, sort=False)[col]
        for w in windows:
            df[f"{col}_R{w}M"] = grouped.transform(
                lambda s, w=w: s.rolling(window=w, min_periods=1).sum()
            )

    df.index = original_order[: len(df)]
    return df.sort_index()
