"""Data-quality profiling.

Three helpers are exposed:

* :func:`profile` — per-column descriptive stats (type, null %, unique
  count, top values, percentiles). Useful both as a pre-modelling sanity
  check and as a shareable artefact for stakeholders.
* :func:`chi_squared_screen` — a one-shot chi-squared test of each numeric
  feature against the label, after quantile-binning. Features with
  ``p > 0.05`` are probably noise.
* :func:`rank_order_table` — deciles × target-rate table that powers the
  classic rank-order plot. A monotonic trend is evidence the feature
  carries ordinal signal.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def profile(df: pd.DataFrame, exclude: Iterable[str] = ()) -> pd.DataFrame:
    """Return one row per column summarising dtype, nulls and distribution."""
    excluded = set(exclude)
    records = []
    for col in df.columns:
        if col in excluded:
            continue
        s = df[col]
        record: dict[str, object] = {
            "column": col,
            "dtype": str(s.dtype),
            "count": int(s.count()),
            "null_pct": round(s.isna().mean() * 100, 3),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            desc = s.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            for k in ("mean", "std", "min", "1%", "5%", "25%", "50%", "75%", "95%", "99%", "max"):
                if k in desc.index:
                    record[k] = float(desc[k])
        else:
            top = s.value_counts(dropna=True).head(5)
            record["top_values"] = ", ".join(f"{v!r}({c})" for v, c in top.items())
        records.append(record)
    return pd.DataFrame(records)


def chi_squared_screen(X: pd.DataFrame, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Chi-squared test of each column in ``X`` against binary label ``y``.

    Numeric columns are quantile-binned first. Columns with a single
    non-null value are skipped.
    """
    y = y.astype(int)
    results = []
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series):
            binned = _safe_qcut(series, bins)
        else:
            binned = series.astype("category")
        if binned.nunique(dropna=True) < 2:
            continue
        table = pd.crosstab(binned, y)
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi2, pval, dof, _ = chi2_contingency(table.values)
        results.append(
            {"feature": col, "chi2": float(chi2), "p_value": float(pval), "dof": int(dof)}
        )
    return pd.DataFrame(results).sort_values("chi2", ascending=False, ignore_index=True)


def rank_order_table(feature: pd.Series, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Return the (bin, size, positive rate, log-odds) table for one feature."""
    binned = _safe_qcut(feature, bins)
    df = pd.DataFrame({"bin": binned, "y": y.astype(int).values})
    grouped = df.groupby("bin", observed=True)["y"].agg(["size", "mean"])
    grouped = grouped.rename(columns={"size": "count", "mean": "positive_rate"})
    # Smoothed log-odds — tiny epsilon keeps the transform defined at the
    # extremes where no positives (or all positives) land.
    p = grouped["positive_rate"].clip(1e-4, 1 - 1e-4)
    grouped["log_odds"] = np.log(p / (1 - p))
    return grouped.reset_index()


def _safe_qcut(series: pd.Series, bins: int) -> pd.Series:
    try:
        return pd.qcut(series, q=bins, duplicates="drop")
    except ValueError:
        # Fall back to equal-width bins when the distribution is too
        # degenerate for quantile cutting.
        return pd.cut(series, bins=bins, duplicates="drop")
