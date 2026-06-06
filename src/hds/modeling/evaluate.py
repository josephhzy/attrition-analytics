"""Evaluation metrics that HR stakeholders actually look at.

We expose four families of metrics:

* Ranking quality — ROC AUC.
* Operational quality at a percentile threshold — precision, recall,
  lift, F1, flag count.
* A sweep across percentiles so the precision-recall trade-off can be
  seen at a glance.
* Monthly breakdowns, used to show performance stability over time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ThresholdMetrics:
    percentile: float
    threshold: float
    flag_count: int
    flag_rate: float
    precision: float
    recall: float
    f1: float
    lift: float


def binarise_at_percentile(scores: np.ndarray, percentile: float) -> tuple[np.ndarray, float]:
    """Return (predictions, threshold) flagging the top ``1 - percentile`` scores.

    Employees whose score exactly equals the threshold are not flagged
    (strict ``>`` inequality). On discrete or low-cardinality score
    distributions this can make the actual flag rate lower than expected.
    Use a slightly lower percentile if a specific flag-count target is
    required.
    """
    if not 0.0 < percentile < 1.0:
        raise ValueError("percentile must lie in (0, 1)")
    threshold = float(np.quantile(scores, percentile))
    preds = (scores > threshold).astype(int)
    return preds, threshold


def metrics_at_percentile(
    y_true: np.ndarray, scores: np.ndarray, percentile: float
) -> ThresholdMetrics:
    """Compute operational metrics at a percentile threshold."""
    y_true = np.asarray(y_true).astype(int)
    preds, threshold = binarise_at_percentile(scores, percentile)
    base_rate = float(np.mean(y_true)) or 1e-12
    precision = float(precision_score(y_true, preds, zero_division=0))
    recall = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    return ThresholdMetrics(
        percentile=percentile,
        threshold=threshold,
        flag_count=int(preds.sum()),
        flag_rate=float(preds.mean()),
        precision=precision,
        recall=recall,
        f1=f1,
        lift=precision / base_rate,
    )


def threshold_sweep(
    y_true: np.ndarray, scores: np.ndarray, percentiles: list[float]
) -> pd.DataFrame:
    """Evaluate at each percentile in ``percentiles`` and return one row each."""
    rows = [asdict(metrics_at_percentile(y_true, scores, p)) for p in percentiles]
    return pd.DataFrame(rows)


def summarise(y_true: np.ndarray, scores: np.ndarray, percentile: float) -> dict[str, float]:
    """High-level summary used in reports and CLI output."""
    m = metrics_at_percentile(y_true, scores, percentile)
    try:
        auc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc = float("nan")
    return {
        "auc": auc,
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "lift": m.lift,
        "flag_rate": m.flag_rate,
        "flag_count": float(m.flag_count),
    }


def confusion(y_true: np.ndarray, scores: np.ndarray, percentile: float) -> pd.DataFrame:
    """2×2 confusion matrix as a labelled DataFrame."""
    preds, _ = binarise_at_percentile(scores, percentile)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=["actual_stay", "actual_resign"],
        columns=["predicted_stay", "predicted_resign"],
    )


def monthly_breakdown(
    df: pd.DataFrame,
    y_true_col: str,
    score_col: str,
    month_col: str = "ASOF_MONTH",
    percentile: float = 0.9,
) -> pd.DataFrame:
    """Compute per-month metrics — shows whether the model is stable."""
    rows = []
    for month, sub in df.groupby(month_col):
        if sub[y_true_col].nunique() < 2:
            continue
        summary = summarise(sub[y_true_col].to_numpy(), sub[score_col].to_numpy(), percentile)
        summary["month"] = month
        summary["n"] = len(sub)
        rows.append(summary)
    out = pd.DataFrame(rows)
    cols = ["month", "n"] + [c for c in out.columns if c not in ("month", "n")]
    return out[cols] if not out.empty else out
