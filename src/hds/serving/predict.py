"""Monthly prediction entry point.

Given a cleaned, feature-engineered employee-month frame and a fitted
model, :func:`score_frame` returns a copy of the frame with:

* ``SCORE`` — predicted probability.
* ``FLAG`` — 0/1 after the percentile threshold is applied to the scoring
  frame.
"""

from __future__ import annotations

import pandas as pd

from hds.modeling.evaluate import binarise_at_percentile
from hds.modeling.pipeline import FittedModel


def score_frame(
    model: FittedModel,
    df: pd.DataFrame,
    percentile: float | None = None,
) -> pd.DataFrame:
    """Add ``SCORE`` and ``FLAG`` columns to ``df``."""
    percentile = percentile if percentile is not None else model.threshold_percentile
    out = df.copy()
    out["SCORE"] = model.predict_proba(df)
    preds, _ = binarise_at_percentile(out["SCORE"].to_numpy(), percentile)
    out["FLAG"] = preds
    return out
