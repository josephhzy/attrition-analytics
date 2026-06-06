"""Fairness / subgroup evaluation.

What this module computes — and what it does not.

**Computes**, per subgroup (e.g. grade band, tenure band, gender):

* ``n`` — subgroup size.
* ``auc`` — ranking quality within the subgroup.
* ``precision``, ``recall``, ``f1``, ``lift`` — operational quality at
  the configured percentile threshold.
* ``flag_rate`` — fraction of the subgroup flagged.
* ``flag_ratio_vs_overall`` — flag rate relative to the whole scored
  population. Values outside the ``[1 - tolerance, 1 + tolerance]``
  band (default ±20 %) are surfaced for review.
* ``status`` — ``ok`` / ``flag_rate_high`` / ``flag_rate_low`` /
  ``unstable`` (below ``min_n`` or single-class label).

**Does not** compute causal fairness, individual-level counterfactuals,
or automated remediation. Fairness here is **diagnostic**: a material
disparity prompts a feature audit, threshold review, or subgroup
threshold decision — never a silent model change.

Small subgroups are reported with a status of ``unstable`` and their
numeric metrics are returned unchanged, so consumers can choose to hide
them from leadership views without losing the record.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hds.modeling.evaluate import binarise_at_percentile

# Default minimum subgroup size below which metrics are flagged unstable.
# 30 is the conventional small-sample threshold; can be overridden.
DEFAULT_MIN_N: int = 30
DEFAULT_FLAG_RATE_TOLERANCE: float = 0.20  # ±20 % of overall flag rate


def subgroup_metrics(
    df: pd.DataFrame,
    y_true_col: str,
    score_col: str,
    subgroup_col: str,
    percentile: float = 0.9,
    min_n: int = DEFAULT_MIN_N,
    flag_rate_tolerance: float = DEFAULT_FLAG_RATE_TOLERANCE,
) -> pd.DataFrame:
    """Evaluate the model within each level of ``subgroup_col``.

    Subgroups smaller than ``min_n`` or containing only one class are
    still returned but tagged ``status="unstable"`` so that consumers
    can exclude them from reports without losing the record.
    """
    if subgroup_col not in df.columns:
        return pd.DataFrame()

    # The global threshold — this is what makes disparate-impact visible.
    # If each subgroup used its own percentile, flag rate would be
    # identical across subgroups by construction.
    global_preds, _ = binarise_at_percentile(df[score_col].to_numpy(), percentile)
    overall_flag_rate = float(global_preds.mean())

    rows = []
    for value, sub in df.groupby(subgroup_col, dropna=False):
        n = len(sub)
        unstable = n < min_n or sub[y_true_col].nunique() < 2
        sub_mask = df[subgroup_col].eq(value) if not pd.isna(value) else df[subgroup_col].isna()

        if unstable:
            rows.append(
                _unstable_row(
                    subgroup_col, value, n, overall_flag_rate, global_preds[sub_mask.to_numpy()]
                )
            )
            continue

        rows.append(
            _stable_metrics(
                subgroup_col=subgroup_col,
                value=value,
                n=n,
                sub=sub,
                sub_preds=global_preds[sub_mask.to_numpy()],
                y_true_col=y_true_col,
                score_col=score_col,
                overall_flag_rate=overall_flag_rate,
                flag_rate_tolerance=flag_rate_tolerance,
            )
        )

    out = pd.DataFrame(rows)
    column_order = [
        "subgroup",
        "value",
        "n",
        "auc",
        "precision",
        "recall",
        "f1",
        "lift",
        "flag_rate",
        "flag_count",
        "flag_ratio_vs_overall",
        "fpr",
        "status",
    ]
    return out[[c for c in column_order if c in out.columns]] if not out.empty else out


def fairness_report(
    df: pd.DataFrame,
    y_true_col: str,
    score_col: str,
    subgroups: list[str],
    percentile: float = 0.9,
    min_n: int = DEFAULT_MIN_N,
    flag_rate_tolerance: float = DEFAULT_FLAG_RATE_TOLERANCE,
) -> pd.DataFrame:
    """Concatenate subgroup metrics across several attributes."""
    frames = [
        subgroup_metrics(
            df,
            y_true_col,
            score_col,
            sg,
            percentile=percentile,
            min_n=min_n,
            flag_rate_tolerance=flag_rate_tolerance,
        )
        for sg in subgroups
    ]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _stable_metrics(
    *,
    subgroup_col: str,
    value: object,
    n: int,
    sub: pd.DataFrame,
    sub_preds: np.ndarray,
    y_true_col: str,
    score_col: str,
    overall_flag_rate: float,
    flag_rate_tolerance: float,
) -> dict[str, object]:
    """Metrics for a subgroup large enough to report reliably.

    Operational metrics (precision, recall, F1, lift) are computed using
    the **global** threshold applied within the subgroup, so that
    disparate impact is visible. AUC is a ranking metric and is
    independent of any threshold.
    """
    from sklearn.metrics import (  # local import — avoids top-level dep
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = sub[y_true_col].to_numpy().astype(int)
    scores = sub[score_col].to_numpy()
    flag_rate = float(sub_preds.mean())
    precision = float(precision_score(y, sub_preds, zero_division=0))
    recall = float(recall_score(y, sub_preds, zero_division=0))
    f1 = float(f1_score(y, sub_preds, zero_division=0))
    base_rate = float(y.mean()) or 1e-12
    try:
        auc = float(roc_auc_score(y, scores))
    except ValueError:
        auc = float("nan")
    flag_ratio = flag_rate / (overall_flag_rate or 1e-12)
    # False positive rate: of the true negatives in the subgroup, how many
    # did we flag? Required for predictive parity / FPR-parity audits —
    # the third leg of the demographic / equal opportunity / predictive
    # parity trio.
    negatives = y == 0
    n_negatives = int(negatives.sum())
    fpr = float(sub_preds[negatives].mean()) if n_negatives else float("nan")
    return {
        "subgroup": subgroup_col,
        "value": value,
        "n": n,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "lift": precision / base_rate,
        "flag_rate": flag_rate,
        "flag_count": int(sub_preds.sum()),
        "flag_ratio_vs_overall": flag_ratio,
        "fpr": fpr,
        "status": _status(flag_ratio, flag_rate_tolerance),
    }


def _status(flag_ratio: float, tolerance: float) -> str:
    if pd.isna(flag_ratio):
        return "unknown"
    if flag_ratio > 1 + tolerance:
        return "flag_rate_high"
    if flag_ratio < 1 - tolerance:
        return "flag_rate_low"
    return "ok"


def _unstable_row(
    subgroup_col: str,
    value: object,
    n: int,
    overall_flag_rate: float,
    sub_preds: np.ndarray,
) -> dict[str, object]:
    """Build a row for subgroups too small or too one-sided to report."""
    flag_rate = float(sub_preds.mean()) if sub_preds.size else float("nan")
    return {
        "subgroup": subgroup_col,
        "value": value,
        "n": n,
        "auc": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "lift": float("nan"),
        "flag_rate": flag_rate,
        "flag_count": int(sub_preds.sum()),
        "flag_ratio_vs_overall": (
            flag_rate / overall_flag_rate if overall_flag_rate else float("nan")
        ),
        "fpr": float("nan"),
        "status": "unstable",
    }
