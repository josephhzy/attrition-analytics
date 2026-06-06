"""Population Stability Index (PSI).

PSI quantifies how much the distribution of a feature has shifted between
a reference population (typically the training data) and a current
population (usually the latest month being scored). It is the
industry-standard early warning for silent model degradation.

Rules of thumb:

* ``PSI < 0.10`` — no material change.
* ``0.10 ≤ PSI < 0.25`` — moderate shift, investigate.
* ``PSI ≥ 0.25`` — material shift, retraining recommended.

The helpers here are scikit-learn-free and deterministic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-6


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Quantile bin edges on the reference distribution."""
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.quantile(reference[~np.isnan(reference)], quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Unique so that a highly concentrated distribution doesn't crash
    # ``np.histogram`` with zero-width bins.
    return np.unique(edges)


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute the PSI between two 1-D numeric samples."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    ref_clean = reference[~np.isnan(reference)]
    cur_clean = current[~np.isnan(current)]
    if ref_clean.size == 0 or cur_clean.size == 0:
        return float("nan")
    edges = _bin_edges(ref_clean, bins)
    if edges.size < 3:
        return 0.0
    ref_hist, _ = np.histogram(ref_clean, bins=edges)
    cur_hist, _ = np.histogram(cur_clean, bins=edges)
    ref_pct = ref_hist / ref_hist.sum()
    cur_pct = cur_hist / cur_hist.sum()
    ref_pct = np.where(ref_pct == 0, _EPS, ref_pct)
    cur_pct = np.where(cur_pct == 0, _EPS, cur_pct)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    bins: int = 10,
    warn_threshold: float = 0.10,
    alert_threshold: float = 0.25,
) -> pd.DataFrame:
    """Compute PSI across ``columns`` and label each with a severity flag."""
    rows = []
    for col in columns:
        if col not in reference.columns or col not in current.columns:
            continue
        if not pd.api.types.is_numeric_dtype(reference[col]):
            continue
        value = psi(reference[col].to_numpy(), current[col].to_numpy(), bins=bins)
        rows.append(
            {
                "feature": col,
                "psi": value,
                "severity": _severity(value, warn_threshold, alert_threshold),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def _severity(value: float, warn: float, alert: float) -> str:
    if np.isnan(value):
        return "unknown"
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"
