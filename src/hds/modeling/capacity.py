"""Business-capacity-based evaluation.

HR teams do not review 10,000 flags a month — they review whatever the
HRBP team can realistically cover. This module re-expresses model
performance in those terms:

* Given a monthly review capacity of N employees, how many actual
  resigners does the model place in the top-N?
* What is the expected number of true positives vs false positives at
  capacities of 5 %, 10 % and 15 % of headcount?
* What is the implied cost trade-off given assumed per-case review cost
  and per-regrettable-attrition cost?

These numbers are what an HR business partner or workforce-planning lead actually needs for capacity decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CapacityPoint:
    review_capacity: int
    review_pct: float
    true_positives: int
    false_positives: int
    precision: float
    captured_resigners_pct: float
    estimated_review_cost: float
    estimated_attrition_cost_avoided: float
    net_value: float


def capacity_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    capacities_pct: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20),
    cost_per_review: float = 150.0,
    cost_per_regrettable_attrition: float = 30_000.0,
    intervention_success_rate: float = 0.25,
) -> pd.DataFrame:
    """Return the capacity-vs-value curve as a DataFrame.

    Assumptions — all editable by the caller:

    * ``cost_per_review`` — blended HRBP hour cost of reviewing one
      flagged employee.
    * ``cost_per_regrettable_attrition`` — recruiting + onboarding +
      productivity cost of losing one person. Public benchmarks place
      this at 6–12 months of salary.
    * ``intervention_success_rate`` — fraction of true positives who are
      retained *because* HR intervened. Conservative by default.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    total = len(y_true)
    total_resigners = int(y_true.sum())
    order = np.argsort(-scores)

    rows = []
    for pct in capacities_pct:
        k = max(1, int(round(total * pct)))
        top = order[:k]
        tp = int(y_true[top].sum())
        fp = k - tp
        precision = tp / k if k else 0.0
        captured = tp / total_resigners if total_resigners else float("nan")
        review_cost = k * cost_per_review
        avoided = tp * intervention_success_rate * cost_per_regrettable_attrition
        rows.append(
            {
                "review_pct": pct,
                "review_capacity": k,
                "true_positives": tp,
                "false_positives": fp,
                "precision": precision,
                "captured_resigners_pct": captured,
                "estimated_review_cost": review_cost,
                "estimated_attrition_cost_avoided": avoided,
                "net_value": avoided - review_cost,
            }
        )
    return pd.DataFrame(rows)


def recommended_capacity(curve: pd.DataFrame, key: str = "net_value") -> pd.Series:
    """Row of the capacity curve with the highest value of ``key``."""
    if curve.empty:
        return pd.Series(dtype=float)
    return curve.loc[curve[key].idxmax()]
